// ultra-text/mini: static text as one mesh. Keep the two constructors independently
// tree-shakeable, so an app drawing strings does not load the HTML layout code.
/* eslint-disable @typescript-eslint/prefer-includes, @typescript-eslint/prefer-string-starts-ends-with, @typescript-eslint/restrict-plus-operands */
import * as THREE from 'three/webgpu'

// x is measured in texels, along the plane for Text or in each glyph's UVs for DomText.
const mask = (x: THREE.Node<'float'>) => {
  const canvas = document.createElement('canvas')
  // One 8-bit channel (`RedFormat`) with mipmaps, read at up to 16 samples when tilted.
  const map = new THREE.CanvasTexture(
    canvas,
    undefined,
    undefined,
    undefined,
    undefined,
    undefined,
    THREE.RedFormat,
    undefined,
    16,
  )
  // The slope at the outline is one screen pixel wide at any zoom, and twice as steep to make
  // up for the blur of the texture filter.
  const cover = THREE.TSL.texture(map).r.sub(0.5).div(x.div(2).fwidth().min(0.5)).add(0.5).clamp()
  return [canvas, map, cover] as const
}

// Half-texel copies soften the edge without cutting off mixed-direction lines in Firefox.
const finish = (canvas: HTMLCanvasElement, g: CanvasRenderingContext2D) => {
  canvas.remove()
  g.drawImage(canvas, 0.5, 0.5)
  g.drawImage(canvas, -0.5, -0.5)
}

/** The font, with any option of Three.js' `MeshBasicNodeMaterial` (`color`, `opacity`, `side`…). */
export interface TextOptions extends Omit<
  THREE.MeshBasicNodeMaterialParameters,
  'colorNode' | 'transparent'
> {
  /**
   * CSS `font` shorthand, such as `'600 64px Inter'`. The size is both the resolution of the
   * letters and their size in world units: scale the mesh to fit the scene.
   */
  font: string
}

/** A string drawn by the browser, as one mesh centred on its position. */
export class Text extends THREE.Mesh<THREE.PlaneGeometry, THREE.MeshBasicNodeMaterial> {
  /**
   * The string; `\n` starts a new line. It reads in the direction of the page (`dir`). Call
   * `rebuild()` after changing it.
   */
  declare text: string
  /** Settles once the letters are drawn: in the fallback font, with a warning, when `font` fails. */
  declare readonly ready: Promise<unknown>
  /** Draws `text` again. */
  declare readonly rebuild: () => Promise<unknown>
  /** Frees the GPU memory. */
  declare readonly dispose: () => void

  constructor(text: string, { font, ...options }: TextOptions) {
    const [canvas, map, cover] = mask(THREE.TSL.positionLocal.x)
    super(
      undefined,
      new THREE.MeshBasicNodeMaterial({
        transparent: true,
        // Browsers blend text in sRGB, Three.js in linear light, which thins dark letters:
        // square what the letter leaves uncovered for black, leave it for white.
        colorNode: THREE.TSL.vec4(
          THREE.TSL.materialColor,
          THREE.TSL.materialColor.g.sqrt().mix(THREE.TSL.sub(2, cover), 1).mul(cover),
        ),
        depthWrite: false,
        ...options,
      }),
    )
    this.text = text
    this.ready = (this.rebuild = async () => {
      await document.fonts.load(font, this.text).catch(console.warn)
      const g = canvas.getContext('2d')!
      let width = 0
      let height = 0
      const layout = () => {
        // White on opaque black: Safari ignores the canvas option `alpha: false`, and a
        // transparent canvas would upload every edge as full white.
        g.fillRect(0, 0, width, 1e4)
        // Room for marks and swashes that leave the font's box, here and on the sides.
        height = 32
        g.textAlign = 'center'
        g.fillStyle = '#fff'
        g.font = font
        this.text.split('\n').forEach((line) => {
          const metrics = g.measureText(line)
          g.fillText(line, width / 2, (height += metrics.fontBoundingBoxAscent))
          width = Math.max(width, metrics.width + metrics.fontBoundingBoxAscent)
          height += metrics.fontBoundingBoxDescent
        })
      }
      // In the page while it draws, so that letters follow its direction and its font smoothing:
      // Macs draw them bolder without it.
      document.body.appendChild(canvas)
      // Once to measure, then for real: a new size clears the canvas and its settings.
      layout()
      canvas.width = width
      canvas.height = height + 32
      layout()
      finish(canvas, g)
      map.dispose()
      this.geometry.dispose()
      this.geometry = new THREE.PlaneGeometry(canvas.width, canvas.height)
    })()
    this.dispose = () => {
      map.dispose()
      this.geometry.dispose()
      this.material.dispose()
    }
  }
}

/** One drawing of a letter, or of a word in scripts whose letters join, in the letter texture. */
interface Cell extends TextMetrics {
  /** Distances from the pen to the cell's edges, in texels, with room for the soft edge. */
  l: number
  r: number
  t: number
  b: number
  /** The pen in the texture. */
  x: number
  y: number
}

/**
 * The text of an element where the page puts it: wrapping, fonts, sizes, colours, kerning and
 * scripts come from the browser. One CSS pixel is one world unit, and the element's bottom-left
 * corner sits at the mesh's position, as in the full version.
 */
export class DomText extends THREE.Mesh<THREE.BufferGeometry, THREE.MeshBasicNodeMaterial> {
  /** Settles once the letters are drawn. */
  declare readonly ready: Promise<void>
  /** Reads the element again, after its text, style or size changed. */
  declare readonly rebuild: () => Promise<void>
  /** Frees the GPU memory. */
  declare readonly dispose: () => void

  /**
   * `source` must be laid out in the page. To hide it and keep it readable by screen readers, use
   * `clip-path: inset(100%)`. `options` are those of Three.js' `MeshBasicNodeMaterial`, such as
   * `opacity` or `side`.
   */
  constructor(
    source: HTMLElement,
    options?: Omit<THREE.MeshBasicNodeMaterialParameters, 'color' | 'colorNode' | 'transparent'>,
  ) {
    // sRGB bytes as the page has them.
    const color = THREE.TSL.vertexColor().div(255)
    const [canvas, map, coverage] = mask(THREE.TSL.uv().x)
    // Square opacity for light ink to match browser blending.
    const cover = coverage.mul(color.a, color.g.mix(1, color.a))
    super(
      undefined,
      new THREE.MeshBasicNodeMaterial({
        transparent: true,
        // Browsers blend text in sRGB, Three.js in linear light, which thins dark letters:
        // square what the letter leaves uncovered for black, leave it for white.
        colorNode: THREE.TSL.vec4(
          THREE.TSL.sRGBTransferEOTF(color) as THREE.Node<'vec3'>,
          color.g.mix(THREE.TSL.sub(2, cover), 1).mul(cover),
        ),
        depthWrite: false,
        ...options,
      }),
    )
    this.ready = (this.rebuild = async () => {
      // Layout requests the web fonts the element needs. Safari's `ready` does not lay out by
      // itself.
      source.getBoundingClientRect()
      await document.fonts.ready
      // In main memory: faster to start, and Chrome's accelerated canvas draws letters of about
      // 200 px bolder on a Mac.
      const g = canvas.getContext('2d', { willReadFrequently: true })!
      let low = 1
      let most = 4
      let wide = 1
      const layout = () => {
        // Boxes of 1 x 1 px hold text for screen readers only, as `.sr-only`: they stay out with all
        // that is in them (2). Other elements are entered (3), texts are read (1), and the source
        // itself is not asked.
        const walker = document.createTreeWalker(
          source,
          5,
          (child: Node & Partial<Pick<Element, 'closest' | 'clientWidth' | 'clientHeight'>>) =>
            child.closest ? (child.clientWidth! * child.clientHeight! - 1 ? 3 : 2) : 1,
        )
        const root = source.getBoundingClientRect()
        const range = new Range()
        let node: globalThis.Text | null
        const cells: Record<string, Cell> = {}
        const colors: number[] = []
        const position: number[] = []
        const uv: number[] = []
        let y = 0
        let x = 0
        // White on opaque black: Safari ignores the canvas option `alpha: false`, and a
        // transparent canvas would upload every edge as full white.
        g.fillRect(0, 0, wide, low)
        low = 1
        while ((node = walker.nextNode() as globalThis.Text | null)) {
          const parent = node.parentNode as HTMLElement
          const style = getComputedStyle(parent)
          // Texels per CSS pixel: sharp up to 4x, within 256 texels per em or the screen's own.
          const k = Math.min(
            most,
            Math.max(256 / parseFloat(style.fontSize), devicePixelRatio + 0.01),
          )
          g.textAlign = 'left'
          // Chinese, Japanese and Korean share characters that each draws its own way. Set before
          // the font: Safari reads the language only then. A shadow root ends the search, and
          // reads in the language of the page.
          canvas.lang = (parent.closest<HTMLElement>('[lang]') ?? document.documentElement).lang
          // At its CSS size, which picks the letters of fonts with optical sizes. Again with its
          // capitals: the canvas knows small ones only, and ignores a font it does not know. Not
          // read back from the canvas, where Chrome leaves out the angle of `oblique 10deg`.
          g.font =
            style.fontVariantCaps +
            ' ' +
            (g.font =
              style.fontStyle +
              ' ' +
              style.fontWeight +
              ' ' +
              style.fontSize +
              ' ' +
              style.fontFamily)
          // The canvas resolves every CSS colour, `oklch()` and `color-mix()` included. No letter
          // comes near its corner.
          g.clearRect(0, 0, 1, 1)
          g.fillStyle = style.color
          g.fillRect(0, 0, 1, 1)
          const ink = g.getImageData(0, 0, 1, 1).data
          g.clearRect(0, 0, 1, 1)
          g.fillStyle = '#fff'
          // `normal` is not a value here: it leaves the zero.
          g.letterSpacing = '0px'
          g.letterSpacing = style.letterSpacing
          for (const word of new Intl.Segmenter([], { granularity: 'word' }).segment(node.data))
            // `replace` only hands over each match with its place, in fewer bytes than a loop.
            word.segment.replace(
              // From an emoji or a letter of a joining script to the end of its word or to a Latin
              // letter, letters that may form an f-ligature, or one letter with its marks. Letters
              // that are spaced out form no ligature.
              parseFloat(style.letterSpacing)
                ? /[\u0600-\u1cff\p{So}]\W*|\S\p{M}*/gu
                : /[\u0600-\u1cff\p{So}]\W*|f[fijl]+|\S\p{M}*/gu,
              (text, index: number) => {
                const transform = style.textTransform + index
                range.setStart(node!, word.index + index)
                // Nothing wide yet, on the side where the letter starts.
                const start = range.getBoundingClientRect()
                range.setEnd(node!, word.index + index + text.length)
                if (/^l/.test(transform)) text = text.toLowerCase()
                if (/^u/.test(transform)) text = text.toUpperCase()
                if (/ze0/.test(transform)) text = text[0]!.toUpperCase() + text.slice(1)
                // Its boxes as one: an Arabic word with digits has two. Without the empty one that Safari
                // adds where the direction changes, at the end of the text before, even a line above.
                let box: DOMRect | undefined
                for (const next of range.getClientRects())
                  if (next.width) {
                    if (box) next.x = Math.min(next.x, box.x)
                    box = next
                  }
                if (box) {
                  // Brackets face the way their run reads: a letter that starts on its right reads
                  // right-to-left. At the start of a line Firefox answers for the line before. Two pixels
                  // of margin, as Safari rounds some boxes only.
                  const rtl =
                    box.bottom - start.bottom < 2 ? box.x < start.x : style.direction == 'rtl'
                  g.direction = rtl ? 'rtl' : 'ltr'
                  const key = text + g.font + style.fontStyle + g.letterSpacing + rtl + canvas.lang
                  let cell = cells[key]
                  if (!cell) {
                    cell = cells[key] = g.measureText(text) as Cell
                    cell.b = (cell.actualBoundingBoxDescent * k + 9) | 0
                    cell.t = (cell.actualBoundingBoxAscent * k + 9) | 0
                    cell.l = (cell.actualBoundingBoxLeft * k + 9) | 0
                    // Safari does not measure the slant it gives a font without italics, up to a
                    // quarter of the height.
                    cell.r = (cell.actualBoundingBoxRight * k + cell.t / 4 + 9) | 0
                    if (x > 2000) {
                      y = low
                      x = 0
                    }
                    cell.x = x + cell.l
                    cell.y = y + cell.t
                    wide = Math.max(wide, (x = cell.x + cell.r))
                    low = Math.max(low, cell.y + cell.b)
                    g.scale(k, k)
                    // The Arabic mark is invisible: without it Firefox does not mirror a bracket, nor
                    // does Safari in Arabic fonts. Only there: Chrome and Safari load the Arabic file
                    // of a web font for it. Not measured: Safari then misses what a letter has beyond
                    // its box, as an f does.
                    g.fillText(rtl ? text + '\u061c' : text, cell.x / k, cell.y / k)
                    g.resetTransform()
                  }
                  for (const corner of '312021' as unknown as number[]) {
                    const i = corner & 1 ? cell.r : -cell.l
                    const j = corner > 1 ? cell.b : -cell.t
                    uv.push(cell.x + i, cell.y + j)
                    position.push(
                      box.x -
                        root.x +
                        i / k +
                        // Browsers trim the blank half of a full-width opening bracket.
                        ((/\p{Ps}/u.test(text) &&
                          box.width < cell.width * 0.8 &&
                          box.width - cell.width) as number),
                      // From the bottom: a hyphen on the line before belongs to the box too.
                      root.bottom - box.bottom + cell.fontBoundingBoxDescent - j / k,
                      0,
                    )
                    colors.push(...ink)
                  }
                }
                return ''
              },
            )
        }
        return new THREE.BufferGeometry()
          .setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2))
          .setAttribute('color', new THREE.Float32BufferAttribute(colors, 4))
          .setAttribute('position', new THREE.Float32BufferAttribute(position, 3))
      }
      // In the page while it draws, so that letters follow its font smoothing: Macs draw them
      // bolder without it. Fixed, so that it takes no room there.
      document.body.appendChild(canvas).style.position = 'fixed'
      // Once to measure, coarser while the letters do not fit the textures of every GPU, then for
      // real: a new size clears the canvas and its settings.
      for (; layout(), low > 4096;) most *= 0.7
      canvas.width = wide
      canvas.height = low
      map.dispose()
      this.geometry.dispose()
      this.geometry = layout()
      map.flipY = false
      map.repeat.set(1 / wide, 1 / low)
      finish(canvas, g)
    })()
    this.dispose = () => {
      map.dispose()
      this.geometry.dispose()
      this.material.dispose()
    }
  }
}
