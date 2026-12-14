import { readPixels } from './render-pixels.js'
import { OrthographicCamera, Scene, WebGPURenderer } from 'three/webgpu'

const { document, innerWidth: width, innerHeight: height } = globalThis
const camera = new OrthographicCamera(0, width, height, 0, 0.1, 1000)
camera.position.z = 10
async function loadFont() {
  const font = await new globalThis.FontFace('Bench', "url('/latin.ttf')").load()
  document.fonts.add(font)
}
const errors = []
const clock = () => performance.now()
const digits = (n) => String(n % 100000).padStart(5, '0')

function check(condition, message) {
  if (!condition) throw Error(message)
}

async function setup(expected) {
  const renderer = new WebGPURenderer({ antialias: false })
  renderer.setSize(width, height)
  renderer.setClearColor(0xffffff)
  await renderer.init()
  const { device, isWebGPUBackend } = renderer.backend
  check(isWebGPUBackend && device, 'Expected native WebGPU')
  const { vendor, architecture, device: id, description, isFallbackAdapter } = device.adapterInfo
  const adapter = { vendor, architecture, id, description, isFallbackAdapter }
  const label = [vendor, architecture, id, description].join(' ').toLowerCase()
  check(
    isFallbackAdapter === false &&
      !/swiftshader|llvmpipe|software|warp\b/.test(label) &&
      label.includes(expected.toLowerCase()),
    'Unexpected adapter, requested ' + expected + ', got ' + JSON.stringify(adapter),
  )
  device.addEventListener('uncapturederror', (event) => errors.push(event.error.message))
  renderer.onDeviceLost = (event) => errors.push(event.message)
  renderer.info.autoReset = false
  return { renderer, scene: new Scene(), queue: device.queue, adapter }
}

function validate({ scene, renderer }, stats, { glyphs, quality, atlas }) {
  const meshes = []
  scene.traverseVisible((object) => {
    if (object.isMesh) meshes.push(object)
  })
  const draws = renderer.info.render.drawCalls
  check(
    meshes.length === 1 &&
      meshes[0].geometry.instanceCount === glyphs &&
      meshes[0].material.quality === quality &&
      stats.draws === 1 &&
      stats.glyphs === glyphs &&
      ['gpu', 'cpu'].includes(stats.atlasMode) &&
      (atlas === 'auto' || atlas === stats.atlasMode) &&
      draws > 0,
    'Unexpected text geometry, sampling or atlas ' + JSON.stringify(stats),
  )
  return {
    glyphs,
    textDraws: stats.draws,
    rendererDraws: draws,
    quality,
    atlasMode: stats.atlasMode,
    atlasWidth: stats.atlasWidth,
    atlasHeight: stats.atlasHeight,
    bytes: stats.textStorageBytes,
  }
}

// Render the exact measured state again for readback outside the timed section.
// Read the canvas in the same task as render(), before the browser presents it.
async function pixels({ renderer, scene, queue }) {
  renderer.render(scene, camera)
  const data = await readPixels(renderer)
  let ink = 0
  for (let i = 0; i < data.length; i += 4) if (data[i] < 200 && data[i + 3]) ink++
  check(ink > 5000 && ink < (width * height) / 2, 'Invalid ink coverage ' + ink)
  const hash = await crypto.subtle.digest('SHA-256', data)
  await queue.onSubmittedWorkDone()
  check(!errors.length, errors.join('\n'))
  return new Uint8Array(hash).toHex()
}

async function teardown({ renderer }) {
  await renderer.dispose()
  renderer.domElement.width = renderer.domElement.height = 1
  check(!errors.length, errors.join('\n'))
}

function source(kind) {
  const root = document.createElement('section')
  root.style.cssText = 'position:fixed;inset:0;font:20px/24px Bench;color:#111'
  if (kind === 'paragraph') {
    root.textContent = 'Proportional text for first frames. '.repeat(35)
  } else {
    for (let i = 0; i < 200; i++) {
      const tag = document.createElement('div')
      tag.setAttribute('data-text-block', '')
      tag.style.cssText =
        'position:absolute;left:' +
        ((i % 20) * 64 + 2) +
        'px;top:' +
        (Math.floor(i / 20) * 72 + 20) +
        'px'
      tag.textContent = digits(i * 37 + 17)
      root.append(tag)
    }
  }
  document.body.append(root)
  root.getBoundingClientRect()
  return root
}

export async function display(config) {
  const { arm, kind, atlas, quality, startup, warmup } = config
  if (!warmup) await loadFont()
  const entry = arm === 'baseline' ? '/baseline/index.js' : 'ultra-text'
  let lib = startup ? undefined : await import(entry)
  const target = await setup(config.adapter)
  const { renderer, scene, queue, adapter } = target
  let root = warmup ? undefined : source(kind)
  const options = { observe: false, atlasMode: atlas, quality }
  let owner, object
  try {
    renderer.info.reset()
    const start = clock()
    let imported
    if (startup) {
      lib = await import(entry)
      imported = clock()
    }
    let prepared = start
    if (warmup) {
      // Count the warmup call and any contention with the font request in totalMs.
      const loading = loadFont()
      if (arm === 'warm') lib.DomText.prewarmGpu(renderer, { atlasMode: atlas, quality })
      await loading
      root = source(kind)
      prepared = clock()
    } else if (arm === 'prepared' || arm === 'compiled') {
      owner = await lib.prepareSdfText(renderer, root, options)
      await queue.onSubmittedWorkDone()
      prepared = clock()
    }
    let foreground = prepared
    if (arm === 'compiled') {
      object = owner.create()
      await renderer.compileAsync(object, camera, scene)
      await queue.onSubmittedWorkDone()
      foreground = clock()
    }
    object ??= owner ? owner.create() : await lib.DomText.create(renderer, root, options)
    scene.add(object)
    const ready = clock()
    renderer.render(scene, camera)
    const submitted = clock()
    await queue.onSubmittedWorkDone()
    const done = clock()
    if (startup) {
      const requests = performance.getEntriesByName(import.meta.resolve(entry), 'resource')
      check(
        requests.length === 1 && requests[0].startTime >= start,
        'Expected a fresh entry import',
      )
    }
    const stats = (owner ?? object).stats
    const render = validate(target, stats, config)
    const hash = await pixels(target)
    if (owner) {
      const second = owner.create()
      owner.dispose()
      scene.remove(object)
      object.dispose()
      object = second
      scene.add(second)
      check((await pixels(target)) === hash, 'Surviving copy changed after owner disposal')
    }
    return {
      arm,
      adapter,
      render,
      hash,
      ...(startup && {
        importMs: imported - start,
        createMs: ready - imported,
        drawMs: done - imported,
      }),
      prepareMs: prepared - start,
      compileMs: foreground - prepared,
      readyMs: ready - foreground,
      submittedMs: submitted - foreground,
      foregroundMs: done - foreground,
      totalMs: done - start,
      layoutMs: stats.layoutReadMs,
      atlasMs: stats.atlasBuildMs,
      geometryMs: stats.geometryBuildMs,
    }
  } finally {
    object?.dispose()
    owner?.dispose()
    await teardown(target)
  }
}

const orders = [
  ['baseline', 'default', 'tabular'],
  ['default', 'tabular', 'baseline'],
  ['tabular', 'baseline', 'default'],
  ['tabular', 'default', 'baseline'],
  ['default', 'baseline', 'tabular'],
  ['baseline', 'tabular', 'default'],
]

function edits(k, tick) {
  return Array.from({ length: k }, (_, j) => {
    const i = (j * 113 + tick * 17) % 2000
    return [i, digits(i * 31 + (tick + 1) * 337)]
  })
}

async function counter(target, packets, render) {
  const { batch, renderer, scene, queue, texture, geometry } = target
  const samples = []
  for (const packet of packets) {
    renderer.info.reset()
    const start = clock()
    await batch.setTexts(packet)
    const ready = clock()
    renderer.render(scene, camera)
    const submitted = clock()
    await queue.onSubmittedWorkDone()
    const done = clock()
    samples.push({
      readyMs: ready - start,
      submittedMs: submitted - start,
      foregroundMs: done - start,
    })
    check(
      batch.atlasTexture === texture &&
        batch.mesh.geometry === geometry &&
        batch.stats.atlasBuildMs === 0 &&
        batch.stats.draws === 1 &&
        batch.stats.glyphs === render.glyphs &&
        batch.mesh.material.quality === render.quality &&
        renderer.info.render.drawCalls === render.rendererDraws,
      'Counter changed geometry, atlas, quality or draw count',
    )
  }
  return { samples, hash: await pixels(target) }
}

export async function counters(config) {
  await loadFont()
  const { atlas, quality, k, reps, rounds } = config
  const [baseline, candidate] = await Promise.all([
    import('/baseline/index.js'),
    import('ultra-text'),
  ])
  const entries = Array.from({ length: 2000 }, (_, i) => ({
    text: digits(i * 31),
    position: [
      (((i % 40) + 0.5) * width) / 40,
      height - ((Math.floor(i / 40) + 0.5) * height) / 50,
      0,
    ],
  }))
  const targets = {}
  const setupRows = []
  const rows = []
  try {
    for (const arm of orders[0]) {
      const lib = arm === 'baseline' ? baseline : candidate
      const target = await setup(config.adapter)
      targets[arm] = target
      const { renderer, scene, queue, adapter } = target
      const options = {
        atlasMode: atlas,
        quality,
        extraGlyphs: '0123456789',
        css: 'font:10px/1.2 Bench;color:#111',
        ...(arm === 'tabular' ? { layout: 'tabular' } : {}),
      }
      const start = clock()
      const batch = await lib.TextBatch.create(renderer, entries, options)
      target.batch = batch
      target.texture = batch.atlasTexture
      target.geometry = batch.mesh.geometry
      scene.add(batch)
      const readyMs = clock() - start
      renderer.info.reset()
      renderer.render(scene, camera)
      await queue.onSubmittedWorkDone()
      const totalMs = clock() - start
      const render = validate(target, batch.stats, config)
      target.render = render
      check(target.texture.generateMipmaps === (quality === 'high'), 'Unexpected counter mipmaps')
      setupRows.push({ arm, adapter, render, hash: await pixels(target), readyMs, totalMs })
    }

    for (let round = -1; round < rounds; round++) {
      const packets = Array.from({ length: reps }, (_, i) => edits(k, (round + 1) * reps + i))
      for (const arm of orders[round < 0 ? 0 : round % orders.length]) {
        const target = targets[arm]
        rows.push({ round, arm, ...(await counter(target, packets, target.render)) })
      }
    }
    return { setupRows, rows }
  } finally {
    for (const target of Object.values(targets)) {
      target.batch?.dispose()
      await teardown(target)
    }
    check(!document.querySelector('[data-ultra-text-host]'), 'Leaked batch host')
  }
}
