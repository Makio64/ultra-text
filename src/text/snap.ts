import type { GlyphLayout } from '../types.js'

/**
 * @internal Moves a glyph onto the pixel grid of `pixelSnap` and records the move. `column`
 * is its origin in quarter device pixels and `row` the bottom of its text box in layout
 * pixels down the page, each counted from any whole one. The box takes the nearest row, a
 * half going down the page, as the browser paints a line. The origin takes the nearest
 * quarter pixel where the browser draws glyph masks: under 162 device pixels per em.
 *
 * `lean` is how far under its own nearest row the glyph's line starts. The browser rounds
 * the line first and a box where that leaves it, so a box held off the line's rows by a
 * fraction (the text beside a superscript) can end a row away from its own nearest one.
 */
export function snapGlyph(
  glyph: {
    -readonly [
      K in keyof Pick<GlyphLayout, 'fontSize' | 'originX' | 'lineBottom' | 'snap'>
    ]: GlyphLayout[K]
  },
  column: number,
  row: number,
  grid: readonly [number, number],
  lean = 0,
  target?: [number, number],
): void {
  // Coordinates reach here through float arithmetic; the bias keeps a half a half.
  const x =
    glyph.fontSize * grid[0] < 648 ? (Math.floor(column + 0.5 + 1e-6) - column) / grid[0] : 0
  const y = (row - Math.floor(row - lean + 0.5 + 1e-6)) / grid[1]
  glyph.originX += x
  glyph.lineBottom += y
  if (target) {
    target[0] = x
    target[1] = y
    glyph.snap = target
  } else {
    glyph.snap = [x, y]
  }
}
