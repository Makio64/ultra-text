// One device, two isolated pages, one same-browser comparison. No cloud device service.
import assert from 'node:assert/strict'
import { randomUUID } from 'node:crypto'
import { readFileSync } from 'node:fs'
import { createServer } from 'node:http'
import { createSecureServer } from 'node:http2'
import { resolve } from 'node:path'
import { parseArgs } from 'node:util'
import { gzipSync } from 'node:zlib'
import { dist, imports, renderAssets } from './render-assets.js'

const {
  values: { host = '127.0.0.1', port = '0', cert, key, baseline },
} = parseArgs({
  options: Object.fromEntries(
    ['host', 'port', 'cert', 'key', 'baseline'].map((k) => [k, { type: 'string' }]),
  ),
})
assert(baseline, 'Pass --baseline /path/to/previous/dist')
assert(
  (cert && key) || (!cert && !key && host === '127.0.0.1'),
  'Use --cert and --key for HTTPS on the LAN',
)
const builds = [renderAssets(resolve(baseline)), renderAssets(dist)]
const prefix = '/' + randomUUID() + '/'
let reference

function page(current) {
  return `<!doctype html><meta name="viewport" content="width=device-width,initial-scale=1">
  <meta charset="utf-8"><title>ultra-text render test</title>
  <style>body{font:16px system-ui;margin:1em}pre{white-space:pre-wrap}</style>
  <h2>ultra-text · ${current ? 'Candidate' : 'Reference'}</h2><pre>Loading…</pre>
  <script type="importmap">${JSON.stringify({ imports })}</script>
  <script type="module">
    const status = document.querySelector('pre')
    const errors = []
    const viewport = [innerWidth, innerHeight, devicePixelRatio]
    window.addEventListener('error', e => errors.push(e.message))
    window.addEventListener('unhandledrejection', e => errors.push(String(e.reason)))
    let report, lock
    try {
      lock = await navigator.wakeLock?.request('screen').catch(() => null)
      const { checkRender } = await import('./fixture.js')
      status.textContent = 'Checking WebGPU…'
      const gpu = await checkRender(false, ${current})
      status.textContent = 'Checking WebGL2…'
      const gl = await checkRender(true, ${current})
      if (viewport[0] !== innerWidth || viewport[1] !== innerHeight || viewport[2] !== devicePixelRatio)
        throw Error('The viewport changed during capture. Keep the device orientation fixed.')
      report = {viewport, gpu, gl, errors}
    } catch (error) {
      report = {error:String(error),stack:error.stack}
    } finally {
      await lock?.release().catch(() => {})
    }
    const response = await fetch('./result', {method:'POST',body:JSON.stringify(report)})
    status.textContent = await response.text()
    if (response.ok && ${!current}) location.replace('../1/')
  </script>`
}

function finish(ok, message, res) {
  console.log(message)
  process.exitCode = ok ? 0 : 1
  res.writeHead(ok ? 200 : 400, { 'Content-Type': 'text/plain; charset=utf-8' }).end(message)
  server.close()
  clearTimeout(expire)
  // Mobile browsers keep HTTP/2 sessions open between navigations.
  setTimeout(() => process.exit(process.exitCode), 1500).unref()
}

async function serve(req, res) {
  const name = req.url.slice(prefix.length)
  if (req.url.startsWith(prefix) && /^[01]\//.test(name)) {
    const i = Number(name[0])
    const file = name.slice(2)
    res.setHeader('Cache-Control', 'no-store')
    if (req.method === 'GET') {
      if (!file) {
        res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' }).end(page(i === 1))
        return
      }
      const path = builds[i](file)
      if (path) {
        const data = readFileSync(path)
        res.setHeader('Content-Type', file.endsWith('.js') ? 'text/javascript' : 'font/ttf')
        if (req.headers['accept-encoding']?.includes('gzip')) {
          res.setHeader('Content-Encoding', 'gzip')
          res.end(gzipSync(data, { level: 1 }))
        } else res.end(data)
        return
      }
    } else if (req.method === 'POST' && file === 'result') {
      let body = ''
      for await (const chunk of req) {
        body += chunk
        assert(body.length < 65536, 'Oversized device report')
      }
      const result = JSON.parse(body)
      console.log(JSON.stringify({ build: i, ...result }))
      if (result.error) throw Error(result.error)
      assert.deepEqual(result.errors, [])
      assert.equal(result.gpu.software, false, 'Expected a hardware adapter')
      const gpu = Object.keys(result.gpu.frames).length
      const gl = Object.keys(result.gl.frames).length
      assert(gpu && gl, 'Both backends must render')
      if (!i) {
        reference = result
        res.end('Reference recorded')
      } else {
        assert.deepEqual(result, reference)
        finish(true, `Passed · ${gpu} WebGPU and ${gl} WebGL2 captures match`, res)
      }
      return
    }
  }
  res.writeHead(404).end()
}
const handle = (req, res) => serve(req, res).catch((e) => finish(false, String(e), res))
const server = cert
  ? createSecureServer(
      { allowHTTP1: true, cert: readFileSync(cert), key: readFileSync(key) },
      handle,
    )
  : createServer(handle)
const expire = setTimeout(() => {
  console.error('Device run timed out')
  process.exit(1)
}, 180000)
server.listen(Number(port), host, () =>
  console.log(`${cert ? 'https' : 'http'}://${host}:${server.address().port}${prefix}0/`),
)
