// The rasterizer's optional parts: SVG shapes, and text shown much larger than its bake.
import type { GlyphRequest, GlyphShapePath } from '../types.js'
import type { glyphPainter, LargeText, MagnifiedSlots, MeasuredGlyph } from './rasterize.js'

/** Shapes use the same texel-plane contract as font glyphs, with their baseline at box bottom. */
export function measureShape(
  request: GlyphRequest,
  bakeSize: number,
  padding: number,
): MeasuredGlyph {
  const shape = request.shape!
  const scale = bakeSize / 1000
  const [x0, y0, x1, y1] = shape.bounds
  const planeX0 = x0 * scale - padding
  const planeX1 = x1 * scale + padding
  const planeY0 = (shape.box[1] - y1) * scale - padding
  const planeY1 = (shape.box[1] - y0) * scale + padding
  return {
    request,
    width: Math.max(2, Math.ceil(planeX1 - planeX0) + 2),
    height: Math.max(2, Math.ceil(planeY1 - planeY0) + 2),
    planeX0,
    planeX1,
    planeY0,
    planeY1,
    descent: 0,
    advance: 0,
    drawOffsetX: 0,
    x: 0,
    y: 0,
    flags: 0,
  }
}

/** Draw one retained mask; bitmap requests supply authored per-path colours. */
export function drawShapeSlot(
  context: CanvasRenderingContext2D,
  glyph: MeasuredGlyph,
  bakeSize: number,
  offsetY = 0,
): void {
  const shape = glyph.request.shape!
  const top = glyph.y + offsetY
  const scale = bakeSize / 1000
  const prepare = (target: CanvasRenderingContext2D, x: number, y: number) => {
    target.setTransform(
      scale,
      0,
      0,
      scale,
      x - glyph.planeX0 + 1,
      y + glyph.planeY1 + 1 - shape.box[1] * scale,
    )
    // The ink bounds may be cropped by a viewport; never spill into adjacent atlas slots.
    target.beginPath()
    target.rect(
      shape.bounds[0],
      shape.bounds[1],
      shape.bounds[2] - shape.bounds[0],
      shape.bounds[3] - shape.bounds[1],
    )
    target.clip()
  }
  const draw = (context: CanvasRenderingContext2D, item: GlyphShapePath) => {
    context.save()
    try {
      if (item.clip) {
        context.beginPath()
        context.rect(
          item.clip[0],
          item.clip[1],
          item.clip[2] - item.clip[0],
          item.clip[3] - item.clip[1],
        )
        context.clip()
      }
      if (shape.bitmap && item.color) {
        const [r, g, b, a] = item.color
        context.fillStyle = `rgba(${r * 255},${g * 255},${b * 255},${a})`
      }
      context.strokeStyle = context.fillStyle
      let path = new Path2D(item.d)
      const stroke = item.stroke
      if (stroke?.nonScaling) {
        const transformed = new Path2D()
        const [a, b, c, d, e, f] = item.transform
        transformed.addPath(path, { a, b, c, d, e, f })
        path = transformed
      } else context.transform(...item.transform)
      if (stroke) {
        context.lineWidth = stroke.width
        context.lineCap = stroke.lineCap
        context.lineJoin = stroke.lineJoin
        context.miterLimit = stroke.miterLimit
        context.setLineDash(stroke.dash ? [...stroke.dash] : [])
        context.lineDashOffset = stroke.dashOffset ?? 0
        context.stroke(path)
      } else context.fill(path, item.fillRule ?? 'nonzero')
    } finally {
      context.restore()
    }
  }
  context.save()
  try {
    prepare(context, glyph.x, top)
    if (shape.image) context.drawImage(shape.image, 0, 0, ...shape.box)
    else if (shape.bitmap && shape.paths.some((path) => path.opacityGroups?.length)) {
      // Canvas applies opacity to each paint. Isolate SVG element/group opacity so
      // overlapping children and fill/stroke are composited before the alpha scales.
      const stack: { id: number; alpha: number; context: CanvasRenderingContext2D }[] = []
      const close = () => {
        const group = stack.pop()!
        const parent = stack.at(-1)?.context ?? context
        parent.save()
        try {
          parent.setTransform(1, 0, 0, 1, 0, 0)
          parent.globalAlpha = group.alpha
          parent.drawImage(group.context.canvas, stack.length ? 0 : glyph.x, stack.length ? 0 : top)
        } finally {
          parent.restore()
          group.context.canvas.width = group.context.canvas.height = 0
        }
      }
      try {
        for (const item of shape.paths) {
          const groups = item.opacityGroups ?? []
          let shared = 0
          while (shared < stack.length && stack[shared]!.id === groups[shared]?.[0]) shared++
          while (stack.length > shared) close()
          for (let i = shared; i < groups.length; i++) {
            const canvas = context.canvas.ownerDocument.createElement('canvas')
            canvas.width = glyph.width
            canvas.height = glyph.height
            const target = canvas.getContext('2d')
            if (!target) throw new Error('SVG opacity compositing requires Canvas 2D')
            prepare(target, 0, 0)
            stack.push({ id: groups[i]![0], alpha: groups[i]![1], context: target })
          }
          draw(stack.at(-1)?.context ?? context, item)
        }
        while (stack.length) close()
      } finally {
        for (const group of stack) group.context.canvas.width = group.context.canvas.height = 0
      }
    } else for (const item of shape.paths) draw(context, item)
  } finally {
    context.restore()
  }
}

/** Han, kana and Hangul with their punctuation. */
const EAST_ASIAN = /^[\u2e80-\ua4cf\uac00-\ud7af\uf900-\ufaff\u{20000}-\u{3ffff}\s]+$/u

type Box = Pick<MeasuredGlyph, 'x' | 'y' | 'width' | 'height'>

/** The part of a slot that holds ink, and four texels around it for what the metrics leave out. */
function inkBox({ x, y, width, height, planeX0, planeY1, ink }: MeasuredGlyph): Box {
  if (!ink) return { x, y, width, height }
  const originX = x - planeX0 + 1
  const baselineY = y + planeY1 + 1
  const left = Math.max(x, Math.floor(originX + ink[0]) - 4)
  const top = Math.max(y, Math.floor(baselineY - ink[3]) - 4)
  return {
    x: left,
    y: top,
    width: Math.min(x + width, Math.ceil(originX + ink[2]) + 4) - left,
    height: Math.min(y + height, Math.ceil(baselineY - ink[1]) + 4) - top,
  }
}

/**
 * @internal Draws the `large` text among `slots`, if there is any. Browsers flatten a glyph's
 * curves into chords, up to a quarter pixel off at any size, and those chords show as facets once
 * magnified. Each glyph is therefore drawn larger on a scratch canvas and averaged down into its
 * slot. The scratch holds only the ink, side by side: on a software canvas every pixel costs, and
 * a slot is mostly padding. `width` is the raster's.
 */
export function drawMagnified(
  context: CanvasRenderingContext2D,
  width: number,
  slots: readonly MeasuredGlyph[],
  large: LargeText,
  bakeSize: number,
  readBack: boolean,
  painterFor: (context: CanvasRenderingContext2D) => ReturnType<typeof glyphPainter>,
): MagnifiedSlots | undefined {
  const used = new Set<string>()
  const keys = new Set<string>()
  for (const { glyphKey, fontSize } of large.glyphs) {
    used.add(glyphKey)
    if (fontSize > large.over * bakeSize) keys.add(glyphKey)
  }
  const largeKeys = [...keys]
  const glyphs = slots.filter(({ request, flags }) => {
    if (request.shape || flags! & 1) return false
    // Letters that `extraGlyphs` holds ready in the same font have no glyph yet.
    const ready = !used.has(request.key)
    return ready ? largeKeys.some((key) => key.startsWith(request.font.key)) : keys.has(request.key)
  })
  if (!glyphs.length) return undefined
  // Between 162 and 324 pixels per em, a GPU canvas in Chrome draws text from distance fields, soft
  // and 5% heavier: larger bakes go past that range. Small ones, of a crowded atlas, stay under it.
  let scale = 4
  if (bakeSize > 40) for (scale = 2; scale * bakeSize < 325;) scale *= 2
  // A software canvas draws text over 256 pixels per em, along either axis, from its outline, and
  // smaller text from masks with longer chords. Four rows for each texel pass that size at a bake
  // of 96, and more columns gain little. The short strokes of East Asian text are as good, and
  // twice as fast, with two rows.
  const columns = readBack ? 2 : scale
  const boxes = glyphs
    .map((glyph) => ({
      ...inkBox(glyph),
      glyph,
      rows: !readBack ? scale : EAST_ASIAN.test(glyph.request.character) ? 2 : 4,
      at: 0,
    }))
    .sort((a, b) => a.rows - b.rows)
  // Strips of at most 4096 pixels, or of one wider box: each begins with a box at 0.
  let filled = 0
  let widest = 0
  let tallest = 0
  boxes.forEach((box, index) => {
    if ((filled + box.width) * columns > 4096 || box.rows !== boxes[index - 1]?.rows) filled = 0
    box.at = filled
    filled += box.width
    widest = Math.max(widest, filled)
    tallest = Math.max(tallest, box.height * box.rows)
  })
  const canvas = context.canvas.cloneNode() as HTMLCanvasElement
  context.canvas.after(canvas)
  try {
    canvas.width = widest * columns
    canvas.height = tallest
    const scratch = canvas.getContext('2d', { willReadFrequently: readBack })
    // Out of canvas memory: this text takes the plain mask too.
    if (!scratch) return undefined
    const painter = painterFor(scratch)
    for (let next = 0; next < boxes.length;) {
      const first = next
      if (first) {
        // Reading a pixel makes the atlas take its copies now: a software canvas that is still
        // waited for is copied whole before it changes.
        if (readBack) context.getImageData(0, 0, 1, 1)
        scratch.setTransform(1, 0, 0, 1, 0, 0)
        scratch.clearRect(0, 0, canvas.width, canvas.height)
      }
      let across = columns
      let down = boxes[first]!.rows
      do {
        const { glyph, x, y, at } = boxes[next]!
        scratch.setTransform(across, 0, 0, down, (at - x) * across, -y * down)
        painter.draw(glyph, true)
      } while (boxes[++next]?.at)
      // Exact halvings: bilinear filtering then averages whole 2x2 blocks in every engine.
      scratch.setTransform(0.5, 0, 0, 0.5, 0, 0)
      scratch.globalCompositeOperation = 'copy'
      for (; down > 2; down /= 2, across /= 2) scratch.drawImage(canvas, 0, 0)
      scratch.globalCompositeOperation = 'source-over'
      for (const { at, x, y, width, height } of boxes.slice(first, next)) {
        const w = width * across
        const h = height * down
        context.drawImage(canvas, at * across, 0, w, h, x, y, width, height)
      }
    }
  } finally {
    canvas.width = canvas.height = 0
    canvas.remove()
  }
  return {
    glyphs,
    refine: (field, rgba, pxRange) => {
      refineContour(field, rgba, width, pxRange, boxes)
    },
  }
}

/**
 * @internal Re-measures the texels next to the contour inside `boxes`, in a field of the CPU
 * encoder. Its transform measures from texel centres, up to half a texel from the edge that
 * crosses a partly covered texel. Here that edge is placed by its coverage along the mask's
 * gradient, as in the GPU encoder, and taken as a line one texel long.
 */
export function refineContour(
  field: Uint8Array,
  rgba: Uint8ClampedArray,
  width: number,
  pxRange: number,
  boxes: readonly Box[],
): void {
  const row = width * 4
  const largest = boxes.reduce((texels, box) => Math.max(texels, box.width * box.height), 0)
  // Squared distances to the nearest edge so far, one box at a time.
  const nearest = new Float32Array(largest)
  const take = (at: number, texel: number, square: number): void => {
    if (square >= nearest[at]!) return
    nearest[at] = square
    const distance = (Math.sqrt(square) * 255) / pxRange
    field[texel] = 128 + (rgba[texel * 4 + 3]! < 128 ? -distance : distance)
  }
  const measure = (at: number, texel: number, across: number, ink: number): void => {
    const alpha = texel * 4 + 3
    const nw = rgba[alpha - row - 4]!
    const ne = rgba[alpha - row + 4]!
    const sw = rgba[alpha + row - 4]!
    const se = rgba[alpha + row + 4]!
    let gx = ne + se - nw - sw + (rgba[alpha + 4]! - rgba[alpha - 4]!) * Math.SQRT2
    let gy = sw + se - nw - ne + (rgba[alpha + row]! - rgba[alpha - row]!) * Math.SQRT2
    const length = Math.sqrt(gx * gx + gy * gy)
    // A stroke thinner than a texel has an edge on both sides: the encoder's value stays.
    if (length < 0.4 * 255) return
    gx /= length
    gy /= length
    // How far a straight edge with this normal lies from the centre of a texel it covers so.
    const ax = Math.abs(gx)
    const ay = Math.abs(gy)
    const major = Math.max(ax, ay)
    const minor = Math.min(ax, ay)
    const part = Math.min(ink, 255 - ink) / 255
    const away =
      2 * major * part < minor
        ? (major + minor) / 2 - Math.sqrt(2 * major * minor * part)
        : (0.5 - part) * major
    const offset = ink < 128 ? away : -away
    take(at, texel, offset * offset)
    // Neighbours along the edge, and diagonal ones, have an edge of their own that is nearer.
    if (ay < 0.9) {
      const past = Math.max(0, ay - 0.5) ** 2
      take(at - 1, texel - 1, (gx + offset) ** 2 + past)
      take(at + 1, texel + 1, (gx - offset) ** 2 + past)
    }
    if (ax < 0.9) {
      const past = Math.max(0, ax - 0.5) ** 2
      take(at - across, texel - width, (gy + offset) ** 2 + past)
      take(at + across, texel + width, (gy - offset) ** 2 + past)
    }
  }
  for (const box of boxes) {
    nearest.fill(1, 0, box.width * box.height)
    // The outermost texels are empty: a box keeps four around its ink, or its slot's padding.
    for (let v = 1; v < box.height - 1; v++) {
      for (let u = 1; u < box.width - 1; u++) {
        const texel = (box.y + v) * width + box.x + u
        const ink = rgba[texel * 4 + 3]!
        if (ink !== 0 && ink !== 255) measure(v * box.width + u, texel, box.width, ink)
      }
    }
  }
}
