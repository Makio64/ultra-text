import { readPixels } from './render-pixels.js'
import { Color, OrthographicCamera, Scene, WebGPURenderer } from 'three/webgpu'
import { DomText, Text, TextBatch } from 'ultra-text'
import { createTrueTypeOutlineProvider } from 'ultra-text/slug'

const { document, innerWidth: width, innerHeight: height, devicePixelRatio } = globalThis
const digits = '0123456789'

export async function checkRender(fallback, current) {
  const font = await (await fetch(new URL('./latin.ttf', import.meta.url))).arrayBuffer()
  document.fonts.add(await new globalThis.FontFace('TestFont', font).load())
  // A narrower '1' makes incorrect position reuse visible even with one bundled font.
  const narrow = new globalThis.FontFace('Narrow', font, {
    unicodeRange: 'U+0031',
    sizeAdjust: '70%',
  })
  document.fonts.add(await narrow.load())
  const outlineProvider = createTrueTypeOutlineProvider(font)
  const renderer = new WebGPURenderer({ forceWebGL: fallback })
  renderer.setPixelRatio(devicePixelRatio)
  renderer.setSize(width, height)
  renderer.setClearColor(0xffffff)
  await renderer.init()
  const backend = renderer.backend
  if (!(fallback ? backend.isWebGLBackend : backend.isWebGPUBackend))
    throw Error('Wrong renderer backend')
  const device = backend.device
  const errors = []
  device?.addEventListener('uncapturederror', (event) => errors.push(event.error.message))
  const camera = new OrthographicCamera(0, width, height, 0, 0.1, 100)
  camera.position.z = 10
  const scene = new Scene()
  const frames = {}

  async function draw(object) {
    scene.add(object)
    renderer.render(scene, camera)
    scene.remove(object)
    if (!fallback) return readPixels(renderer)
    const gl = renderer.getContext()
    const { drawingBufferWidth: w, drawingBufferHeight: h } = gl
    const data = new Uint8Array(w * h * 4)
    gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, data)
    return data
  }

  // Hash decoded RGBA rather than PNG bytes, which can change with the encoder. No thresholds
  // for parity. Reject empty frames even if both paths produce the same image.
  async function frame(object, label, record = true) {
    const data = await draw(object)
    let ink = 0
    for (let i = 0; i < data.length; i += 4) if (data[i] < 200 && data[i + 3]) ink++
    if (ink < 100 || ink > data.length / 8) throw Error(`${label} invalid ink coverage: ${ink}`)
    const digest = await crypto.subtle.digest('SHA-256', data)
    const hash = new Uint8Array(digest).toHex()
    if (record) frames[label] = hash
    return hash
  }

  async function verify(object, label, before, fresh) {
    const after = await frame(object, label)
    if (after === before) throw Error(`${label} edit invisible`)
    const reference = await fresh()
    try {
      if (after !== (await frame(reference, label + '/fresh')))
        throw Error(`${label} differs from fresh capture`)
    } finally {
      reference.dispose()
    }
    return after
  }

  async function blocks(textBackend, atlasMode, quality) {
    const label = `${textBackend}/${atlasMode}/${quality}`
    const analytic = textBackend === 'windfoil' || textBackend === 'slug'
    const root = document.createElement('section')
    root.style.cssText = 'position:fixed;inset:0;font:26px/1.55 TestFont;color:#13285a'
    const lines = [digits, '10000', 'Style', '88990']
    if (!analytic) lines.push('العالم 123  קפה  日本語', 'नमस्ते  é  😀')
    for (const text of lines) {
      const line = document.createElement('div')
      line.setAttribute('data-text-block', '')
      line.textContent = text
      root.append(line)
    }
    document.body.append(root)
    const options = {
      observe: false,
      textBackend,
      atlasMode,
      quality,
      ...(analytic && { [textBackend]: { outlineProvider } }),
    }
    const create = () => DomText.create(renderer, root, options)
    const object = await create()
    try {
      const expected = fallback ? 'sdf' : textBackend
      if (
        object.stats.textBackend !== expected ||
        (!analytic && object.stats.atlasMode !== (fallback ? 'cpu' : atlasMode))
      ) {
        throw Error(`${label} unexpected backend or atlas: ${JSON.stringify(object.stats)}`)
      }
      const first = await frame(object, label)
      // Older baselines may lack the preparation API. Check each new copy against live text,
      // including after another copy and its owner release their references.
      if (current && textBackend === 'sdf') {
        const { prepareSdfText } = await import('ultra-text')
        const owner = await prepareSdfText(renderer, root, options)
        const copy = owner.create()
        try {
          await renderer.compileAsync(copy, camera, scene)
          if ((await frame(copy, label + '/prepared', false)) !== first) {
            throw Error(`${label} prepared copy differs from live text`)
          }
          const clone = copy.clone()
          try {
            copy.dispose()
            owner.dispose()
            if ((await frame(clone, label + '/clone', false)) !== first)
              throw Error(`${label} clone differs after disposal`)
          } finally {
            clone.dispose()
          }
        } finally {
          copy.dispose()
          owner.dispose()
        }
      }
      root.children[1].firstChild.data = '54321'
      root.children[3].firstChild.data = '01234'
      await object.rebuild()
      const next = await verify(object, label + '/content', first, create)
      root.children[1].style.color = '#c53b18'
      root.children[3].style.color = '#147032'
      await object.rebuild()
      await verify(object, label + '/paint', next, create)
    } finally {
      object.dispose()
      root.remove()
    }
  }

  // The default shadow-casting graph binds a specific atlas. Keep a different
  // atlas alive while building the same sample again to catch cross-object reuse.
  async function languages(textShaping) {
    const root = document.createElement('section')
    root.style.cssText =
      'position:fixed;left:0;top:0;width:320px;font:22px/40px sans-serif;color:#13285a;-webkit-text-size-adjust:none;text-size-adjust:none'
    for (const [lang, text] of [
      ['zh-Hans', '清晨，花园里的花开了。'],
      ['zh-Hant', '清晨，花園裡的花開了。'],
      ['ja', '朝の庭に花が咲きました。'],
      ['th', 'เช้านี้ดอกไม้บานในสวน'],
    ]) {
      const line = root.appendChild(document.createElement('div'))
      line.setAttribute('data-text-block', '')
      line.lang = lang
      line.textContent = text
    }
    const other = document.createElement('div')
    other.style.cssText = 'position:fixed;left:0;top:0;font:26px/40px TestFont;color:#13285a'
    other.textContent = digits
    document.body.append(root, other)
    const options = { observe: false, textBackend: 'sdf', textShaping }
    const label = 'languages/' + textShaping
    const create = (source) => DomText.create(renderer, source, options)
    let single, first, second
    try {
      await document.fonts.ready
      single = await create(root)
      const expected = await frame(single, label, false)
      single.dispose()
      single = null
      first = await create(other)
      const before = await frame(first, label + '/other', false)
      second = await create(root)
      if ((await frame(second, label + '/second', false)) !== expected)
        throw Error(label + ' shared the first text atlas')
      if ((await frame(first, label + '/again', false)) !== before)
        throw Error(label + ' changed the first text atlas')
      if (textShaping === 'auto') {
        // Check repeated draws of the same mesh. Unstable sampling at effect
        // boundaries can make individual pixels flicker on mobile GPUs.
        const effects = await DomText.create(renderer, root, {
          ...options,
          quality: 'high',
          outline: { width: 0.9, color: '#da6014' },
          dropShadow: { offsetX: 2, offsetY: -3, blur: 1, color: '#16828b', opacity: 0.75 },
        })
        try {
          const effectLabel = label + '/effects'
          const hash = await frame(effects, effectLabel, false)
          if (hash === expected) throw Error(effectLabel + ' invisible')
          for (let i = 0; i < 3; i++) {
            if ((await frame(effects, effectLabel, false)) !== hash)
              throw Error(effectLabel + ' changed between identical draws')
          }
        } finally {
          effects.dispose()
        }
      }
    } finally {
      second?.dispose()
      first?.dispose()
      single?.dispose()
      root.remove()
      other.remove()
    }
  }

  async function batch(quality, proportional = false) {
    const label = 'batch/' + quality + (proportional ? '/proportional' : '')
    // Fix first-occurrence order so fresh and incremental atlases use the same slot positions.
    const items = [digits, '11111', '44444', '00001'].map((text, i) => ({
      text,
      position: [width / 2, height - 50 - i * 60, 0],
    }))
    const family = proportional ? 'Narrow, TestFont' : 'TestFont'
    const options = { quality, css: `font:32px/1.2 ${family};color:#13285a`, extraGlyphs: digits }
    const styles = document.createElement('style')
    document.head.append(styles)
    items[1].cssClass = 'reading'
    const object = await TextBatch.create(renderer, items, { ...options, layout: 'tabular' })
    const create = () => TextBatch.create(renderer, items, options)
    try {
      let last = await frame(object, label)
      for (const [step, value] of [
        ['digits', '59207'],
        ['parent', '05921'],
        ['scale', '79236'],
        ['restyle', '68816'],
        ['resize', '37'],
        ['restore', '29992'],
      ]) {
        if (step === 'parent') styles.textContent = '[data-ultra-text-host] {scale:0.9}'
        if (step === 'scale') styles.textContent = '.reading {scale:1.25}'
        if (step === 'restyle') styles.textContent = '.reading {color:#ce301a !important}'
        items[1].text = value
        items[3].text = '70042'
        const edits = [
          [1, value],
          [3, items[3].text],
        ]
        // Scaling the whole grid also changes the positions of the other labels.
        if (step === 'parent' || step === 'scale') {
          edits.push([0, items[0].text], [2, items[2].text])
        }
        await object.setTexts(edits)
        last = await verify(object, label + '/' + step, last, create)
        if (proportional) break
      }
    } finally {
      object.dispose()
      styles.remove()
    }
  }

  try {
    if (current) {
      await languages('auto')
      await languages('browser')
    }
    if (fallback) {
      await blocks('auto', 'auto', 'standard')
    } else {
      await blocks('sdf', 'gpu', 'standard')
      await blocks('sdf', 'cpu', 'high')
      await blocks('slug', 'auto', 'high')
      await blocks('windfoil', 'auto', 'high')
      await batch('standard')
      await batch('high')
      await batch('standard', true)
    }
    // The published baseline still has these faults.
    if (current) await siblings(renderer, frame)
    if (current) await seeThrough(renderer, draw)
    if (current && !fallback) await startsLater(renderer, frame, outlineProvider)
    if (current) await shapes(renderer, frame)
    await device?.queue.onSubmittedWorkDone()
    if (errors.length) throw Error(errors.join('\n'))
    if (document.querySelector('[data-ultra-text-host]')) throw Error('Leaked text host')
    return {
      adapter: device?.adapterInfo.architecture,
      software: device?.adapterInfo.isFallbackAdapter,
      frames,
    }
  } finally {
    await renderer.dispose()
  }
}

// Texts with default options and different letters keep their own atlas in one renderer.
async function siblings(renderer, frame) {
  const words = ['First title', 'Second heading', 'Price 42,90']
  const create = (text, i) =>
    Text.create(text, {
      renderer,
      css: { font: '32px/1.2 TestFont', color: '#13285a', width: 340 },
      name: 'sibling-' + i,
    })
  const texts = []
  try {
    const alone = []
    for (const [i, word] of words.entries()) {
      const text = await create(word, i)
      text.position.set(10, 200, 0)
      alone.push(await frame(text, 'alone/' + i, false))
      text.dispose()
    }
    for (const [i, word] of words.entries()) {
      const text = await create(word, i)
      text.position.set(10, 200, 0)
      texts.push(text)
    }
    for (const [i, text] of texts.entries()) {
      if ((await frame(text, 'siblings/' + i, false)) !== alone[i])
        throw Error(`Text ${i} drew with another text's atlas`)
    }
  } finally {
    for (const text of texts) text.dispose()
  }
}

// Glass in an SVG that is drawn as a bitmap shows the backdrop as the browser's own blend does.
async function seeThrough(renderer, draw) {
  const root = document.createElement('div')
  root.style.cssText = 'position:fixed;inset:0;font:20px/1 TestFont'
  // The panes' colour, and their opacities: a group's, a fill's, and both.
  const ink = [40, 120, 220]
  const panes = [
    [1, 1],
    [0.5, 1],
    [1, 0.3],
    [0.6, 0.5],
  ]
  const size = 64
  root.innerHTML =
    '<div data-text-block>A' +
    panes
      .map(
        ([group, fill], i) =>
          `<svg width="${size}" height="${size}" viewBox="0 0 64 64" style="position:absolute;left:${20 + i * 80}px;top:40px"><g opacity="${group}"><rect x="4" y="4" width="56" height="56" fill="rgb(${ink})" fill-opacity="${fill}"/></g></svg>`,
      )
      .join('') +
    '</div>'
  document.body.append(root)
  const stride = renderer.domElement.width
  try {
    for (const backdrop of [
      [255, 255, 255],
      [20, 22, 28],
    ]) {
      root.style.background = `rgb(${backdrop})`
      renderer.setClearColor(new Color(`rgb(${backdrop})`))
      for (const atlasMode of ['auto', 'cpu']) {
        const text = await DomText.create(renderer, root, {
          observe: false,
          atlasMode,
          svg: { render: 'bitmap' },
        })
        try {
          const data = await draw(text)
          for (const [i, [group, fill]] of panes.entries()) {
            const x = Math.round((20 + i * 80 + size / 2) * devicePixelRatio)
            const y = Math.round((40 + size / 2) * devicePixelRatio)
            // WebGL reads its rows from the bottom.
            const row = renderer.backend.isWebGLBackend ? renderer.domElement.height - 1 - y : y
            const shown = [...data.subarray((row * stride + x) * 4, (row * stride + x) * 4 + 3)]
            const opacity = group * fill
            const wanted = ink.map((c, k) => Math.round(c * opacity + backdrop[k] * (1 - opacity)))
            if (shown.some((c, k) => Math.abs(c - wanted[k]) > 4))
              throw Error(
                `see-through/${atlasMode} on ${backdrop}: opacity ${opacity} shows ${shown}, not ${wanted}`,
              )
          }
        } finally {
          text.dispose()
        }
      }
    }
  } finally {
    root.remove()
    renderer.setClearColor(0xffffff)
  }
}

// Curve text with an outline looks the same when it is set in motion later as when it is created
// moving.
async function startsLater(renderer, frame, outlineProvider) {
  const root = document.createElement('div')
  root.style.cssText = 'position:fixed;inset:0;font:40px/2 TestFont;color:#13285a'
  // The test font lacks the last character, so it is a part of its own beside the curves.
  root.innerHTML = '<div data-text-block>Outline 日</div>'
  document.body.append(root)
  const create = (mode) =>
    DomText.create(renderer, root, {
      observe: false,
      textBackend: 'windfoil',
      windfoil: { outlineProvider, fallback: 'sdf-glyphs' },
      outline: { width: 3, color: '#ff8800' },
      motion: { mode, strength: 0 },
    })
  const texts = []
  try {
    texts.push(await create('offset'), await create('none'))
    const [moving, later] = texts
    await frame(later, 'outline/still', false)
    later.setMotion({ mode: 'offset' })
    if ((await frame(later, 'outline/later', false)) !== (await frame(moving, 'outline', false)))
      throw Error('The outline covers text that is set in motion later')
  } finally {
    for (const text of texts) text.dispose()
    root.remove()
  }
}

// Shapes that say the same in another way are the same picture. What a browser reports for them
// differs.
async function shapes(renderer, frame) {
  const root = document.createElement('div')
  root.style.cssText = 'position:fixed;inset:0;font:20px/1 TestFont'
  document.body.append(root)
  const picture = async (shape) => {
    root.innerHTML = `<div data-text-block>A<svg width="96" height="64" viewBox="0 0 48 32" style="position:absolute;left:40px;top:40px">${shape}</svg></div>`
    const text = await DomText.create(renderer, root, { observe: false, svg: true })
    try {
      return await frame(text, shape, false)
    } finally {
      text.dispose()
    }
  }
  // An icon that its viewport cuts on all sides, once from a sheet that the page does not show.
  const icon = '<path d="M-2 -2H26L12 18Z"/>'
  const inner = (at) => `<svg ${at} viewBox="0 0 24 16">${icon}</svg>`
  const sprite = (use, own = '') =>
    `<svg style="display:none"><symbol id="icon" viewBox="0 0 24 16" ${own}>${icon}</symbol></svg><use href="#icon" ${use}/>`
  try {
    for (const [shape, same] of [
      [
        '<rect x="25%" y="25%" width="50%" height="50%"/>',
        '<rect x="12" y="8" width="24" height="16"/>',
      ],
      [
        '<ellipse cx="50%" cy="50%" rx="25%" ry="25%"/>',
        '<ellipse cx="24" cy="16" rx="12" ry="8"/>',
      ],
      // A radius that is not given is the other one. Each is then cut to half its side.
      ['<rect width="36" height="24" rx="6"/>', '<rect width="36" height="24" rx="6" ry="6"/>'],
      ['<rect width="24" height="32" ry="99"/>', '<rect width="24" height="32" rx="12" ry="16"/>'],
      ['<ellipse cx="24" cy="16" rx="10"/>', '<ellipse cx="24" cy="16" rx="10" ry="10"/>'],
      [
        '<rect width="100%" height="100%" rx="20%"/>',
        '<rect width="48" height="32" rx="9.6" ry="9.6"/>',
      ],
      // As large as the viewport, as the `<use>` says or as the symbol says.
      [sprite(''), inner('')],
      [sprite('x="4" width="50%" height="50%"'), inner('x="4" width="24" height="16"')],
      [
        sprite('y="4"', 'x="2" width="24" height="16"'),
        inner('x="2" y="4" width="24" height="16"'),
      ],
      [
        '<svg x="8" y="4" width="32" height="24" viewBox="0 0 64 48"><path d="M16 8h32v24z"/></svg>',
        '<path d="M16 8h16v12z"/>',
      ],
    ]) {
      if ((await picture(shape)) !== (await picture(same)))
        throw Error(`${shape} is not drawn like ${same}`)
    }
  } finally {
    root.remove()
  }
}
