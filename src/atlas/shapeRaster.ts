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
 * slot. The scratch holds only the ink, for a slot is mostly padding. `width` is the raster's.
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
  const boxes = glyphs.map((glyph) => ({ ...inkBox(glyph), glyph, at: 0 }))
  let texels = 0
  let widest = 0
  let tallest = 0
  for (const { width, height } of boxes) {
    texels += width * height
    widest = Math.max(widest, width)
    tallest = Math.max(tallest, height)
  }
  // Chrome draws text over 256 pixels per em from its outline, on a GPU canvas over 324. Smaller
  // text comes from masks with longer chords, whose synthetic bold is up to a tenth too heavy, or
  // from soft distance fields. Every bake goes past both.
  let scale = 2
  while (scale * bakeSize < 325) scale *= 2
  // On a software canvas 2^26 pixels take a tenth of a second: a wall of large text that needs more,
  // in a small bake or in an atlas so crowded that its bake came down, is drawn less large.
  while (readBack && scale > 4 && texels * scale ** 2 > 2 ** 26) scale /= 2
  // Few GPUs take a canvas over 16384 pixels wide, and an iPhone none of more than 2^24 pixels.
  while (scale > 2 && (widest * scale > 16384 || widest * tallest * scale ** 2 > 2 ** 24)) {
    scale /= 2
  }
  // The boxes lie side by side in strips, and a box at 0 begins one. A software canvas is quicker
  // with a small scratch, a GPU canvas with few strips.
  const room = Math.max(widest, (readBack ? 512 : 4096) / scale)
  let filled = 0
  for (const box of boxes) {
    if (filled + box.width > room) filled = 0
    box.at = filled
    filled += box.width
    widest = Math.max(widest, filled)
  }
  // The second canvas takes the halves: a canvas drawn into itself is copied whole first. Small
  // bakes, which are halved more than once, still do that to the smaller canvas.
  const canvas = context.canvas.cloneNode() as HTMLCanvasElement
  const half = canvas.cloneNode() as HTMLCanvasElement
  context.canvas.after(canvas)
  try {
    const [scratch, halves] = [canvas, half].map((each, index) => {
      each.width = (widest * scale) >> index
      each.height = (tallest * scale) >> index
      return each.getContext('2d', { willReadFrequently: readBack })
    })
    // Out of canvas memory: this text takes the plain mask too.
    if (!scratch || !halves) return undefined
    halves.globalCompositeOperation = 'copy'
    const painter = painterFor(scratch)
    for (let next = 0; next < boxes.length;) {
      const first = next
      // The part of the strip that holds letters.
      let columns = 0
      let rows = 0
      if (first) {
        // Reading a pixel makes the atlas take its copies now: a software canvas that is still
        // waited for is copied whole before it changes.
        if (readBack) context.getImageData(0, 0, 1, 1)
        scratch.setTransform(1, 0, 0, 1, 0, 0)
        scratch.clearRect(0, 0, canvas.width, canvas.height)
      }
      do {
        const { glyph, x, y, at, width, height } = boxes[next]!
        columns = at + width
        rows = Math.max(rows, height)
        scratch.setTransform(scale, 0, 0, scale, (at - x) * scale, -y * scale)
        painter.draw(glyph, true)
      } while (boxes[++next]?.at)
      // Exact halvings: bilinear filtering then averages whole 2x2 blocks in every engine.
      let from = canvas
      for (let size = scale; size > 2; size /= 2) {
        const [w, h] = [columns * size, rows * size]
        halves.drawImage(from, 0, 0, w, h, 0, 0, w / 2, h / 2)
        from = half
      }
      for (const { at, x, y, width, height } of boxes.slice(first, next)) {
        context.drawImage(from, at * 2, 0, width * 2, height * 2, x, y, width, height)
      }
    }
  } finally {
    canvas.width = canvas.height = half.width = half.height = 0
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
  // The piece of edge in a texel is about a texel long. Beside it, inside a stroke one texel wide,
  // that would thin the stroke: there the distance is to the middle of the piece.
  const beside = (at: number, texel: number, step: number, toward: number, along: number): void => {
    const thin = rgba[texel * 4 + 3]! >= 128 && rgba[(texel + step) * 4 + 3]! < 128
    take(at, texel, toward ** 2 + (thin ? along : Math.max(0, along - 0.5)) ** 2)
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
      beside(at - 1, texel - 1, -1, gx + offset, ay)
      beside(at + 1, texel + 1, 1, gx - offset, ay)
    }
    if (ax < 0.9) {
      beside(at - across, texel - width, -width, gy + offset, ax)
      beside(at + across, texel + width, width, gy - offset, ax)
    }
  }
  for (const box of boxes) {
    nearest.fill(1, 0, box.width * box.height)
    // The outermost texels are empty: a box keeps four around its ink, or its slot's padding.
    for (let v = 1; v < box.height - 1; v++) {
      for (let u = 1; u < box.width - 1; u++) {
        const texel = (box.y + v) * width + box.x + u
        const alpha = texel * 4 + 3
        const ink = rgba[alpha]!
        // An edge on the border of two texels covers neither in part. The full one measures it.
        const crossed =
          ink === 255
            ? !(rgba[alpha - 4] && rgba[alpha + 4] && rgba[alpha - row] && rgba[alpha + row])
            : ink
        if (crossed) measure(v * box.width + u, texel, box.width, ink)
      }
    }
  }
}
