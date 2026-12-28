/* global document, GPUTextureUsage, GPUBufferUsage, GPUMapMode */
// node scripts/check-sdf-pipeline.js [optional-font.woff2]
import assert from 'node:assert/strict'
import { resolve } from 'node:path'
import { chromium } from 'playwright-core'
import { createServer } from 'vite'

const server = await createServer({
  configFile: false,
  logLevel: 'error',
  server: { host: '127.0.0.1', port: 0, watch: null, hmr: false },
  optimizeDeps: { noDiscovery: true, include: [] },
})
let browser
try {
  await server.listen()
  const url = server.resolvedUrls.local[0]
  browser = await chromium.launch({ channel: 'chrome', args: ['--enable-gpu'] })
  const page = await browser.newPage()
  const errors = []
  page.on('pageerror', (error) => errors.push(error.message))
  const font = process.argv[2]
  if (font) await page.route(url + 'test.woff2', (route) => route.fulfill({ path: resolve(font) }))
  await page.route(url, (route) =>
    route.fulfill({
      contentType: 'text/html',
      body: `<!doctype html><meta charset="utf-8"><style>
    ${font ? '@font-face{font-family:test;src:url(test.woff2)}' : ''}
    div{display:inline-block;white-space:pre-line;font:44px/1.2 test,monospace;color:rgba(190,92,58,.65)}
    .wrap{width:4.5ch;font-size:30px;color:rgb(32,72,224)}
    .split{font-size:32px;color:#083}
    .split span:first-child{color:#c03}
    </style><div>A B\nC</div><div class="wrap">A B C A B C</div><div class="split">fi\u00a0C A</div>`,
    }),
  )
  await page.goto(url)
  const results = await page.evaluate(async () => {
    const { DomText, bakeSdfLines } = await import('/src/vanilla.ts')
    const { createGlyphReveal, createVanillaSdfPipelineAsync, decodeBakedSdf } =
      await import('/src/sdf.ts')
    const lines = [...document.querySelectorAll('div')]
    for (const el of lines.slice(1)) {
      const chars = Array.from(el.textContent)
      el.replaceChildren()
      for (const ch of chars) el.appendChild(document.createElement('span')).textContent = ch
    }
    await document.fonts.ready
    if (!document.fonts.check('44px test')) throw new Error('Failed to load font')
    const device = await (await navigator.gpu.requestAdapter()).requestDevice()
    device.pushErrorScope('validation')
    const writes = { writeTexture: 0, writeBuffer: 0 }
    for (const method of Object.keys(writes)) {
      const original = device.queue[method].bind(device.queue)
      device.queue[method] = (...args) => {
        writes[method]++
        return original(...args)
      }
    }
    const w = 256
    const h = 160
    const transform = [2 / w, 0, 0, 0, 0, 2 / h, 0, 0, 0, 0, 0, 0, -0.9, -0.9, 0, 1]
    const results = []
    for (const [atlasMode, bakeSize] of [
      ['cpu', 48],
      ['cpu', 96],
      ['gpu', 96],
    ]) {
      const cpu = atlasMode === 'cpu'
      const format = cpu ? 'rgba8unorm' : 'rgba8unorm-srgb'
      const pipeline = await createVanillaSdfPipelineAsync(device, { format })
      const options = { atlasMode, bakeSize, cpuWorker: false, observe: false, colorGlyphs: 'none' }
      const first = await DomText.create(lines[0], cpu ? null : device, {
        ...options,
        extraGlyphs: 'fi',
      })
      const live = [first]
      const baked = cpu
        ? decodeBakedSdf(await bakeSdfLines(lines, { bakeSize, cpuWorker: false }))
        : null
      if (cpu) {
        for (const el of lines.slice(1)) {
          live.push(await DomText.create(el, null, { ...options, sharedAtlas: first.atlas }))
        }
        if (live.some((item) => item.atlas !== first.atlas))
          throw new Error('Live atlas was not shared')
      }
      // The live baseline counts drawn glyphs directly. Only the file uses the source reveal map.
      const references = cpu
        ? live.map((item) => pipeline.prepare(item.atlas, item.glyphs, { transform }))
        : []
      const reveal = createGlyphReveal(lines[0].textContent, first.snapshot, first.atlas)
      writes.writeTexture = writes.writeBuffer = 0
      const batches = baked
        ? baked.layouts.map((layout) =>
            pipeline.prepare(baked.atlas, layout.glyphs, { transform, reveal: layout.reveal }),
          )
        : [pipeline.prepare(first.atlas, first.glyphs, { transform, reveal })]
      const uploads = { ...writes }
      writes.writeTexture = writes.writeBuffer = 0
      const target = device.createTexture({
        size: [w, h],
        format,
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
      })
      const readback = device.createBuffer({
        size: w * h * 4,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      })
      const view = target.createView()
      async function draw(batch, count) {
        const encoder = device.createCommandEncoder()
        const pass = encoder.beginRenderPass({
          colorAttachments: [{ view, loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 0] }],
        })
        batch.draw(pass, count)
        pass.end()
        encoder.copyTextureToBuffer({ texture: target }, { buffer: readback, bytesPerRow: w * 4 }, [
          w,
          h,
        ])
        device.queue.submit([encoder.finish()])
        await readback.mapAsync(GPUMapMode.READ)
        const pixels = new Uint8Array(readback.getMappedRange()).slice()
        readback.unmap()
        return pixels
      }
      const frames = []
      for (const [i, item] of live.entries()) {
        const chars = Array.from(item.element.textContent)
        const row = []
        let glyphs = 0
        for (let count = 0; count <= chars.length; count++) {
          if (count && chars[count - 1].trim()) glyphs++
          const pixels = await draw(batches[i], count)
          if (cpu) {
            const expected = await draw(references[i], glyphs)
            if (pixels.some((v, j) => v !== expected[j]))
              throw new Error(
                `Bake ${bakeSize}, layout ${i}, reveal ${count} differs from live SDF`,
              )
          }
          let covered = 0
          let bottom = 0
          let peak = [0, 0, 0, 0]
          for (let j = 0; j < pixels.length; j += 4) {
            if (!pixels[j + 3]) continue
            covered++
            bottom = Math.floor(j / (w * 4))
            if (pixels[j + 3] > peak[3]) peak = Array.from(pixels.subarray(j, j + 4))
          }
          row.push({ covered, bottom, peak })
        }
        frames.push(row)
      }
      results.push({
        atlasMode,
        bakeSize,
        mode: first.atlas.mode,
        reveal: Array.from(reveal),
        frames,
        uploads,
        steady: { ...writes },
      })
      for (const batch of [...batches, ...references]) batch.dispose()
      for (const item of live.reverse()) item.dispose()
      readback.destroy()
      target.destroy()
    }
    const error = await device.popErrorScope()
    if (error) throw new Error(error.message)
    device.destroy()
    return results
  })
  assert.deepEqual(errors, [])
  for (const { atlasMode, bakeSize, mode, reveal, frames, uploads, steady } of results) {
    assert.equal(mode, atlasMode)
    assert.deepEqual(reveal, [1, 3, 5])
    assert.deepEqual(steady, { writeTexture: 0, writeBuffer: 0 })
    assert.equal(uploads.writeTexture, atlasMode === 'cpu' ? 1 : 0)
    assert.equal(uploads.writeBuffer, frames.length * 2)
    const [plain, wrap, split] = frames
    assert.equal(plain[0].covered, 0)
    assert.ok(plain[1].covered > 0)
    assert.deepEqual(plain[2], plain[1])
    assert.ok(plain[3].covered > plain[2].covered)
    assert.deepEqual(plain[4], plain[3])
    assert.ok(plain[5].covered > plain[4].covered)
    assert.ok(plain[5].bottom > plain[4].bottom)
    const expected = atlasMode === 'cpu' ? [124, 60, 38, 166] : [157, 74, 46, 166]
    assert.ok(
      plain[5].peak.every((v, i) => Math.abs(v - expected[i]) <= 2),
      JSON.stringify(plain[5].peak),
    )
    if (atlasMode === 'cpu') {
      assert.ok(wrap.at(-1).bottom > wrap[1].bottom)
      assert.deepEqual(wrap.at(-1).peak, [32, 72, 224, 255])
      assert.ok(split[2].covered > split[1].covered)
      assert.deepEqual(split[3], split[2])
    }
    console.log(
      atlasMode,
      bakeSize,
      frames.flat().length,
      'frames, uploads',
      uploads,
      'steady',
      steady,
    )
  }
} finally {
  await browser?.close()
  await server.close()
}
