import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { once } from 'node:events'
import { existsSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs'
import { createServer } from 'node:http'
import { cpus, platform, release } from 'node:os'
import { dirname, join, resolve } from 'node:path'
import { parseArgs } from 'node:util'
import { chromium } from 'playwright-core'
import { REVISION } from 'three/webgpu'
import { dist, imports, renderAssets } from '../../scripts/render-assets.js'

const { values } = parseArgs({
  options: {
    baseline: { type: 'string' },
    adapter: { type: 'string' },
    luid: { type: 'string' },
    suite: { type: 'string', default: 'all' },
    atlas: { type: 'string', default: 'auto' },
    rounds: { type: 'string', default: '12' },
    out: { type: 'string' },
    smoke: { type: 'boolean', default: false },
  },
})
const { adapter, atlas, suite, smoke, luid } = values
assert(
  values.baseline && adapter?.trim() && values.out,
  'Pass --baseline <ultra-text 1.5.0 package or dist> --adapter <GPU substring> --out <result.json>',
)
assert(['all', 'counters', 'display', 'startup', 'warmup'].includes(suite), 'Unknown suite')
assert(['auto', 'cpu', 'gpu'].includes(atlas), 'Unknown atlas mode')
const rounds = smoke ? 1 : Number(values.rounds)
assert(Number.isSafeInteger(rounds) && rounds > 0, 'Expected a positive number of rounds')
const startup = suite === 'startup'
const warmup = suite === 'warmup'
assert(!startup || smoke || rounds % 2 === 0, 'Use an even number of rounds for startup')
assert(!warmup || smoke || rounds % 6 === 0, 'Use a multiple of six rounds for warmup')
const out = resolve(values.out)
mkdirSync(dirname(out), { recursive: true })
const basePath = resolve(values.baseline)
const baseline = existsSync(join(basePath, 'dist/index.js')) ? join(basePath, 'dist') : basePath
const manifest = join(baseline, '../package.json')
if (existsSync(manifest)) {
  const pkg = JSON.parse(readFileSync(manifest, 'utf8'))
  assert(pkg.name === 'ultra-text' && pkg.version === '1.5.0', 'Expected ultra-text 1.5.0')
} else
  console.warn('No baseline package.json. Verify the reported baseline build hash independently.')

function fingerprint(path) {
  const hash = createHash('sha256')
  for (const file of readdirSync(path, { recursive: true })
    .filter((p) => p.endsWith('.js'))
    .map((p) => p.replaceAll('\\', '/'))
    .sort()) {
    hash.update(file + '\0').update(readFileSync(join(path, file)))
  }
  return hash.digest('hex')
}

const reference = renderAssets(baseline)
const current = renderAssets(dist)
const builds = { baseline: fingerprint(baseline), candidate: fingerprint(dist) }
assert.notEqual(builds.baseline, builds.candidate, 'Both builds are identical')
const html = `<!doctype html><meta charset="utf-8"><link rel="icon" href="data:,">
<style>body{margin:0;color:#111;background:white}</style>
<script type="importmap">${JSON.stringify({ imports })}</script><body>`
const server = createServer((request, response) => {
  const name = new URL(request.url, 'http://localhost').pathname.slice(1)
  if (!name) return response.writeHead(200, { 'Content-Type': 'text/html' }).end(html)
  let path
  if (name === 'trial.js') path = join(import.meta.dirname, name)
  else if (name.startsWith('baseline/')) path = reference(name.replace('baseline/', 'dist/'))
  else path = current(name)
  if (!path) return response.writeHead(404).end()
  const type = name.endsWith('.ttf') ? 'font/ttf' : 'application/javascript'
  response
    .writeHead(200, { 'Content-Type': type, 'Cache-Control': 'no-store' })
    .end(readFileSync(path))
})

const viewport = { width: 1280, height: 720 }
const args = ['--enable-webgpu-developer-features']
if (luid) args.push('--use-adapter-luid=' + luid)
const browser = await chromium.launch({ channel: 'chrome', args })
const report = {
  timestamp: new Date().toISOString(),
  builds,
  viewport,
  args,
  host: {
    platform: platform(),
    release: release(),
    cpu: cpus()[0].model,
    chrome: browser.version(),
    node: process.version,
    three: REVISION,
  },
  settings: { suite, adapter, atlas, rounds, smoke },
  cases: [],
}

async function run(type, config) {
  const page = await browser.newPage({ viewport, deviceScaleFactor: 1 })
  const errors = []
  page.on('pageerror', (error) => errors.push(error.message))
  page.on('console', (message) => {
    if (message.type() === 'error') errors.push(message.text())
  })
  page.on('requestfailed', (request) => errors.push('Failed to load ' + request.url()))
  try {
    await page.goto('http://127.0.0.1:' + server.address().port)
    const sample = await page.evaluate(
      async ({ type, config }) => {
        const bench = await import('/trial.js')
        return bench[type](config)
      },
      { type, config: { ...config, adapter, atlas, rounds } },
    )
    assert.deepEqual(errors, [])
    return sample
  } finally {
    await page.close()
  }
}

function stats(samples) {
  const sorted = samples.toSorted((a, b) => a - b)
  const n = sorted.length
  return {
    median: (sorted[(n - 1) >> 1] + sorted[n >> 1]) / 2,
    p95: sorted[Math.ceil(n * 0.95) - 1],
  }
}

function roundTime(row, metric) {
  if (!row.samples) return row[metric]
  return row.samples.reduce((sum, sample) => sum + sample[metric], 0) / row.samples.length
}

function record(name, config, data) {
  const { setupRows, rows } = data
  const checks = setupRows ?? rows
  report.adapter ??= checks[0].adapter
  const render = checks[0].render
  for (const row of checks) {
    assert.deepEqual(row.adapter, report.adapter, name + ' changed device')
    assert.deepEqual(row.render, render, name + ' changed quality, geometry, draws or atlas')
    assert.equal(row.hash, checks[0].hash, name + ' static pixel mismatch for ' + row.arm)
  }
  const hashes = new Map()
  for (const { round, hash, arm } of rows) {
    if (!hashes.has(round)) hashes.set(round, hash)
    assert.equal(
      hash,
      hashes.get(round),
      name + ' pixel mismatch in round ' + round + ' for ' + arm,
    )
  }
  if (setupRows) {
    assert.equal(
      new Set([setupRows[0].hash, ...hashes.values()]).size,
      rounds + 2,
      name + ' stale pixels',
    )
  }
  const arms = [...new Set(checks.map((r) => r.arm))]
  const summary = {}
  const measured = rows.filter((r) => r.round >= 0)
  const reference = measured.filter((row) => row.arm === 'baseline')
  const metrics = ['readyMs', 'submittedMs', 'foregroundMs']
  if (!setupRows) {
    if (startup) metrics.unshift('importMs', 'createMs', 'drawMs')
    else metrics.unshift('prepareMs', 'compileMs')
    metrics.push('totalMs')
  }
  for (const arm of arms) {
    const group = measured.filter((r) => r.arm === arm)
    assert.equal(group.length, rounds)
    const result = {}
    for (const key of metrics) {
      result[key] = stats(group.map((row) => roundTime(row, key)))
    }
    result.speedup = (summary.baseline ?? result).foregroundMs.median / result.foregroundMs.median
    if (arm !== 'baseline') {
      // Equal browser ticks can differ by a fraction of a nanosecond after subtraction.
      // Compare paired changes at the same precision as the published CSVs.
      result.wins = group.filter((row, i) => {
        const change = roundTime(row, 'foregroundMs') - roundTime(reference[i], 'foregroundMs')
        return Math.round(change * 1e6) < 0
      }).length
    }
    if (!setupRows)
      result.totalSpeedup = (summary.baseline ?? result).totalMs.median / result.totalMs.median
    summary[arm] = result
  }
  report.cases.push({ name, config, render, summary, ...data })
  writeFileSync(out, JSON.stringify(report, null, 2))
  console.log(
    name,
    report.adapter.vendor,
    render.atlasMode,
    render.glyphs,
    'glyphs, pixel checks passed',
  )
  console.table(
    arms.map((arm) => ({
      arm,
      ...Object.fromEntries(metrics.map((key) => [key, +summary[arm][key].median.toFixed(3)])),
      foregroundSpeedup: +summary[arm].speedup.toFixed(2),
      ...(!setupRows && { totalSpeedup: +summary[arm].totalSpeedup.toFixed(2) }),
      wins: summary[arm].wins ?? '—',
    })),
  )
}

try {
  server.listen(0, '127.0.0.1')
  await once(server, 'listening')
  console.log(report.host, report.settings)
  if (suite === 'all' || suite === 'counters') {
    const scenarios = [
      [20, 'standard', 8],
      [20, 'high', 6],
      [100, 'standard', 6],
      [2000, 'standard', 2],
    ]
    for (const [k, quality, reps] of smoke ? scenarios.slice(0, 2) : scenarios) {
      const config = { k, quality, glyphs: 10000, reps: smoke ? 1 : reps }
      record('counters-' + k + '-' + quality, config, await run('counters', config))
    }
  }
  if (suite !== 'counters') {
    const arms = warmup
      ? ['baseline', 'default', 'warm']
      : ['baseline', 'default', 'prepared', 'compiled']
    const orders = startup
      ? [
          [0, 1],
          [1, 0],
        ]
      : warmup
        ? [
            [0, 1, 2],
            [1, 2, 0],
            [2, 0, 1],
            [2, 1, 0],
            [0, 2, 1],
            [1, 0, 2],
          ]
        : [
            [0, 1, 3, 2],
            [1, 2, 0, 3],
            [2, 3, 1, 0],
            [3, 0, 2, 1],
          ]
    for (const kind of ['hud', 'paragraph']) {
      const config = { kind, glyphs: kind === 'hud' ? 1000 : 1085, quality: 'standard' }
      const rows = []
      for (let round = 0; round < rounds; round++) {
        for (const index of orders[round % orders.length]) {
          const arm = arms[index]
          rows.push({ round, ...(await run('display', { ...config, arm, startup, warmup })) })
        }
      }
      record((startup ? 'startup-' : warmup ? 'warmup-' : 'display-') + kind, config, { rows })
    }
  }
  assert.deepEqual(
    builds,
    { baseline: fingerprint(baseline), candidate: fingerprint(dist) },
    'Build changed mid-run',
  )
  report.complete = true
  writeFileSync(out, JSON.stringify(report, null, 2))
  console.log('Results written to ' + out)
} finally {
  await browser.close()
  server.close()
  server.closeAllConnections()
}
