import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { cpus } from 'node:os'
import { performance } from 'node:perf_hooks'
import { REVISION } from 'three/webgpu'
import ultraPackage from '../../package.json' with { type: 'json' }
import { blocksBatch, ultraBatch } from './batches.js'

const ticks = 120
const warmups = 6
const rounds = 24
const patterns = ['one', 'clustered-5%', 'scattered-5%', 'all']

function packet(count, pattern, tick) {
  const size = pattern === 'all' ? count : pattern === 'one' ? 1 : count / 20
  const ids = new Uint32Array(size)
  const xyz = new Float32Array(size * 3)
  for (let i = 0; i < size; i++) {
    let id = i
    if (pattern === 'clustered-5%') id += (tick * 37) % (count - size + 1)
    else if (pattern !== 'all') id = (tick * 37 + i * 83) % count
    ids[i] = id
    xyz[3 * i] = (id % 50) * 32 + tick * 0.125
    xyz[3 * i + 1] = Math.floor(id / 50) * 32 + (tick % 21) * 0.25
    xyz[3 * i + 2] = (id % 3) + (tick % 7) * 0.5
  }
  const start = pattern === 'all' || pattern === 'clustered-5%' ? ids[0] : undefined
  return { ids, xyz, start }
}

function percentile(values, fraction) {
  const sorted = [...values].sort((a, b) => a - b)
  return sorted[Math.ceil(sorted.length * fraction) - 1]
}

function reset(batch, initial) {
  batch.move(initial)
  // In Three r187 the renderer clears update ranges after consuming a dirty attribute.
  batch.attribute.clearUpdateRanges()
}

function verify(batch, initial, packets) {
  reset(batch, initial)
  const expected = initial.xyz.slice()
  const uploaded = batch.attribute.array.slice()
  const bytes = []
  for (const current of packets) {
    const version = batch.attribute.version
    batch.move(current)
    assert.ok(batch.attribute.version > version, 'transform upload missing')
    for (const [i, id] of current.ids.entries()) {
      expected.set(current.xyz.subarray(i * 3, i * 3 + 3), id * 3)
    }
    // Simulate the initial upload and subsequent partial writes on an independent buffer.
    const { array, updateRanges } = batch.attribute
    let components = 0
    if (updateRanges.length) {
      for (const { start, count } of updateRanges) {
        uploaded.set(array.subarray(start, start + count), start)
        components += count
      }
    } else {
      uploaded.set(array)
      components = array.length
    }
    bytes.push(components * array.BYTES_PER_ELEMENT)
    for (let id = 0; id < initial.ids.length; id++) {
      const offset = batch.translationOffset(id)
      for (let axis = 0; axis < 3; axis++)
        assert.equal(uploaded[offset + axis], expected[id * 3 + axis])
    }
    batch.attribute.clearUpdateRanges()
  }
  return percentile(bytes, 0.5)
}

function measure(batch, initial, packets, replays) {
  let elapsed = 0
  for (let n = 0; n < replays; n++) {
    reset(batch, initial)
    const t = performance.now()
    for (const current of packets) {
      batch.move(current)
      batch.attribute.clearUpdateRanges()
    }
    elapsed += performance.now() - t
  }
  return (elapsed * 1000) / (packets.length * replays)
}

const blocksPackage = new URL('../package.json', import.meta.resolve('three-blocks/msdf-text'))
const blocksVersion = JSON.parse(readFileSync(blocksPackage, 'utf8')).version
assert.equal(blocksVersion, '1.0.0', 'verify the matrix buffer instrumentation for this release')
const environment = {
  node: process.version,
  three: REVISION,
  ultraText: ultraPackage.version,
  threeBlocks: blocksVersion,
  cpu: cpus()[0].model,
  platform: process.platform,
  arch: process.arch,
  ticks,
  warmups,
  rounds,
}
const results = []
for (const count of [200, 2000]) {
  const labels = Array.from({ length: count }, (_, id) => 'V' + String(id).padStart(4, '0'))
  const batches = [ultraBatch(labels), blocksBatch(labels)]
  const initial = packet(count, 'all', 0)
  try {
    for (const batch of batches) assert.equal(batch.glyphCount, count * labels[0].length)
    for (const pattern of patterns) {
      const packets = Array.from({ length: ticks }, (_, tick) => packet(count, pattern, tick + 1))
      const bytes = batches.map((batch) => verify(batch, initial, packets))
      const replays = Math.max(2, Math.ceil(40000 / (ticks * packets[0].ids.length)))
      const samples = [[], []]
      for (let round = 0; round < warmups + rounds; round++) {
        for (const i of round % 2 === 0 ? [0, 1] : [1, 0]) {
          const elapsed = measure(batches[i], initial, packets, replays)
          if (round >= warmups) samples[i].push(elapsed)
        }
      }
      results.push({
        labels: count,
        pattern,
        moved: packets[0].ids.length,
        replaysPerRound: replays,
        ...Object.fromEntries(
          ['ultra', 'blocks'].map((name, i) => [
            name,
            {
              p50Us: percentile(samples[i], 0.5),
              p95Us: percentile(samples[i], 0.95),
              requestedBytesP50: bytes[i],
              samplesUs: samples[i],
            },
          ]),
        ),
      })
    }
  } finally {
    for (const batch of batches) batch.dispose()
  }
}

if (process.argv.includes('--json')) console.log(JSON.stringify({ environment, results }, null, 2))
else {
  console.log(environment)
  console.table(
    results.map(({ labels, pattern, moved, ultra, blocks }) => ({
      labels,
      pattern,
      moved,
      'Ultra µs/tick': ultra.p50Us.toFixed(3),
      'Blocks µs/tick': blocks.p50Us.toFixed(3),
      'Ultra bytes/tick': ultra.requestedBytesP50,
      'Blocks bytes/tick': blocks.requestedBytesP50,
    })),
  )
}
