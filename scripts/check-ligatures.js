/* global document */
// node scripts/check-ligatures.js /path/to/vt323.woff2 [story.json]
// A story contains { lines: [{ text: "..." }, ...] }. Keep fonts and game text local.
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { chromium } from 'playwright-core'
import { createServer } from 'vite'

const [, , fontPath, storyPath] = process.argv
assert(fontPath, 'Pass a local VT323 woff2 font path')
const font = readFileSync(fontPath).toString('base64')
const lines = storyPath ? JSON.parse(readFileSync(storyPath, 'utf8')).lines.map((l) => l.text) : []
const server = await createServer({
  configFile: false,
  publicDir: false,
  optimizeDeps: { noDiscovery: true, include: [] },
  server: { host: '127.0.0.1', port: 0, hmr: false, watch: null },
})
let browser
try {
  await server.listen()
  browser = await chromium.launch({ channel: 'chrome', args: ['--disable-gpu'] })
  const page = await browser.newPage({ deviceScaleFactor: 2 })
  const url = server.resolvedUrls.local[0]
  await page.route(url, (route) =>
    route.fulfill({
      contentType: 'text/html',
      body: `<!doctype html><style>@font-face {font-family:VT323;src:url(data:font/woff2;base64,${font})}
    main{font:24px/1 VT323;width:420px}</style><main></main>`,
    }),
  )
  await page.goto(url)
  const failures = await page.evaluate(async (lines) => {
    const { collectDomSnapshot } = await import('/src/dom/snapshot.ts')
    const root = document.querySelector('main')
    if (!(await document.fonts.load('24px VT323')).length) throw Error('VT323 missing')
    const failures = []
    for (const split of [false, true]) {
      for (const text of [...lines, 'fi', 'ff', 'fl']) {
        if (split)
          root.replaceChildren(
            ...Array.from(text, (ch) => {
              const span = document.createElement('span')
              span.textContent = ch
              return span
            }),
          )
        else root.textContent = text
        const pair = /^f[fil]$/.test(text)
        for (let pass = 1; pass <= 2; pass++) {
          const { glyphs, requests } = collectDomSnapshot(root, {})
          const chars = new Map(requests.map((r) => [r.key, r.character]))
          const actual = glyphs.map((g) => chars.get(g.glyphKey)).join('')
          if (actual !== text.replace(/\s/g, '') || (pair && glyphs.some((g) => g.advance <= 0))) {
            failures.push({ split, text, pass, actual })
          }
        }
        if (split && pair) {
          root.lastChild.remove()
          const { glyphs } = collectDomSnapshot(root, {})
          const width = root.firstChild.getBoundingClientRect().width
          if (glyphs.length !== 1 || Math.abs(glyphs[0].advance - width) > 0.1) {
            failures.push({ text, afterRemoval: glyphs[0]?.advance, width })
          }
        }
      }
    }
    return failures
  }, lines)
  assert.deepEqual(failures, [])
  console.log(`VT323 passed ${lines.length} lines and fi, ff, fl in plain and split spans`)
} finally {
  await browser?.close()
  await server.close()
}
