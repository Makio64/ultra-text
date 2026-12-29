// Build first. Optionally compare against a second package on the same browser, GPU and fonts:
// pnpm check:render --baseline /path/to/ultra-text/dist
import assert from 'node:assert/strict'
import { resolve } from 'node:path'
import { dist, imports, renderAssets } from './render-assets.js'
import { parseArgs } from 'node:util'
import { chromium } from 'playwright-core'

const {
  values: { baseline, 'baseline-three': baselineThree, software = false },
} = parseArgs({
  options: {
    baseline: { type: 'string' },
    'baseline-three': { type: 'string' },
    software: { type: 'boolean' },
  },
})
// Each version gets its own page and Three.js caches. Serve only the built ESM graph and the
// bundled test font over an intercepted localhost origin, without a server or external assets.
async function capture(browser, build, viewport, deviceScaleFactor, fallback, three) {
  const asset = renderAssets(build, three)
  const page = await browser.newPage({ viewport, deviceScaleFactor })
  const errors = []
  const pretextRequests = []
  page.on('pageerror', (error) => errors.push(error.message))
  page.on('console', (message) => {
    if (message.type() === 'error') errors.push(message.text())
  })
  page.on('requestfailed', (request) => errors.push(`Failed to load ${request.url()}`))
  await page.route('**/*', (route) => {
    const { pathname } = new URL(route.request().url())
    if (pathname === '/') {
      return route.fulfill({
        contentType: 'text/html',
        body: `<!doctype html><meta charset="utf-8"><script type="importmap">${JSON.stringify({ imports })}</script>`,
      })
    }
    if (pathname.startsWith('/pretext/') || pathname === '/dist/dom/pretext.js') {
      pretextRequests.push(pathname)
    }
    const path = asset(pathname.slice(1))
    if (!path) return route.abort()
    return route.fulfill({ path })
  })

  try {
    await page.goto('http://localhost/')
    const result = await page.evaluate(
      async ({ webgl, current }) => {
        const { checkRender } = await import('/fixture.js')
        return checkRender(webgl, current)
      },
      { webgl: fallback, current: build === dist },
    )
    if (!fallback) {
      assert.equal(
        result.software,
        software,
        'Unexpected WebGPU adapter. Use --software for SwiftShader.',
      )
    }
    // A plain module consumer needs neither the external package nor an import map for Pretext.
    if (build === dist) {
      assert.deepEqual(pretextRequests, [])
      const glyphCount = await page.evaluate(async () => {
        const { collectDomSnapshot } = await import('/dist/vanilla.js')
        const root = globalThis.document.body.appendChild(globalThis.document.createElement('div'))
        root.innerHTML = '<p data-text-block>WebGPU layout</p>'
        const layout = await collectDomSnapshot(root, { layoutEngine: 'pretext' })
        root.remove()
        return layout.glyphs.length
      })
      assert.ok(glyphCount > 0)
      assert.deepEqual(pretextRequests, ['/dist/dom/pretext.js'])
    }
    assert.deepEqual(errors, [])
    const mode = fallback ? 'WebGL2' : result.adapter
    console.log(
      `${mode} ${viewport.width}px @${deviceScaleFactor}x · ${Object.keys(result.frames).length} frames · ${build}`,
    )
    return result
  } finally {
    await page.close()
  }
}

// 1.8.0 reads half a pixel per sample for `quality: 'high'` SDF text and blends Slug's two rays
// without a division. Compare those frames again once the baseline is 1.8.0 or later; each edit is
// still checked against a fresh capture.
const comparable = ({ frames, ...result }) => ({
  ...result,
  frames: Object.fromEntries(
    Object.entries(frames).filter(([label]) => !/^(sdf\/cpu|slug\/auto|batch)\/high/.test(label)),
  ),
})

// Linux Chrome composites with GL by default and has no shared image for a WebGPU canvas, so the
// first getCurrentTexture() loses the device. SwiftShader Vulkan provides that shared image.
const linux = process.platform === 'linux'
const browser = await chromium.launch({
  channel: 'chrome',
  args: software
    ? [
        '--use-angle=swiftshader',
        '--use-webgpu-adapter=swiftshader',
        '--enable-unsafe-webgpu',
        '--enable-unsafe-swiftshader',
        ...(linux ? ['--enable-features=Vulkan', '--use-vulkan=swiftshader'] : []),
      ]
    : [],
})
try {
  console.log(`Chrome ${browser.version()}`)
  for (const [width, dpr, fallback] of [
    [640, 1, false],
    [360, 2, false],
    [360, 1, true],
  ]) {
    const options = [{ width, height: 300 }, dpr, fallback]
    const actual = await capture(browser, dist, ...options)
    if (baseline) {
      const reference = await capture(
        browser,
        resolve(baseline),
        ...options,
        baselineThree && resolve(baselineThree, 'build'),
      )
      assert.deepEqual(comparable(actual), comparable(reference))
    }
  }
} finally {
  await browser.close()
}
