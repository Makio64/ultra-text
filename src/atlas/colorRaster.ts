// Two-pass colour probing and band encoding are unnecessary on monochrome atlases.
import type { GlyphRequest, GlyphSlot, RasterColorBand } from '../types.js'
import { isEmojiGrapheme } from '../dom/clusters.js'
import { registerDeferredColorBleed } from './gpuCommon.js'
import {
  classifyColorBandSlots,
  encodeColorBand,
  splitOpacity,
  takeConfirmedColorKeys,
} from './colorGlyphs.js'
import {
  align4,
  isBetterPacking,
  measureProbeShelves,
  packShelves,
  preparePackingGroup,
  type PackedGlyphs,
  rasterRgbaCache,
  releaseCanvas,
  scaleFont,
  slotOf,
  topOf,
  type glyphPainter,
  type MeasuredGlyph,
  type RasterizeOptions,
} from './rasterize.js'

export { prewarmColorGlyphsWasm } from './colorGlyphs.js'

const PROBE_BAKE_SIZE = 32

function packProbeShelves(
  probeGlyphs: MeasuredGlyph[],
  packingLimit: number,
): { width: number; height: number } | null {
  if (!probeGlyphs.length) return null
  if (probeGlyphs.length <= 4) return packShelves(probeGlyphs, packingLimit, packingLimit)
  let maxW = 4
  let area = 0
  for (const g of probeGlyphs) {
    if (g.width > maxW) maxW = g.width
    area += g.width * g.height
  }
  if (maxW > packingLimit || area > packingLimit * packingLimit) {
    return packShelves(probeGlyphs, packingLimit, packingLimit)
  }
  const group = preparePackingGroup(probeGlyphs)
  const minRequired = align4(probeGlyphs[0]!.height)
  if (minRequired > packingLimit) return null
  const minimumWidth = Math.min(
    packingLimit,
    align4(Math.max(maxW, Math.ceil(area / packingLimit))),
  )
  let bestArea = Infinity
  let bestW = -1
  const bestOut: PackedGlyphs = { width: 0, height: 0 }
  const trial: PackedGlyphs = { width: 0, height: 0 }
  const markLen = (packingLimit >>> 2) + 1
  const tested = new Uint8Array(markLen)
  const tryRange = (start: number, end: number, step: number): void => {
    const lo = Math.max(minimumWidth, align4(start))
    const hi = Math.min(packingLimit, align4(end))
    for (let width = lo; width <= hi;) {
      const maxH = Math.min(packingLimit, Math.floor(bestArea / width))
      if (maxH < minRequired) break
      const minH = align4(Math.max(minRequired, Math.ceil(area / width)))
      if (minH > maxH) break
      const slot = width >>> 2
      if (tested[slot]) {
        width += step
        continue
      }
      tested[slot] = 1
      const overflow = measureProbeShelves(group, width, maxH, trial)
      if (trial.width && (bestW < 0 || isBetterPacking(trial, bestOut))) {
        bestOut.width = trial.width
        bestOut.height = trial.height
        bestArea = trial.width * trial.height
        bestW = width
      }
      if (overflow === Infinity) break
      const nextW = align4(overflow)
      width = nextW > width + step ? nextW : width + step
    }
  }
  if (probeGlyphs.length <= 24 || packingLimit - minimumWidth <= 128) {
    tryRange(minimumWidth, packingLimit, 4)
  } else {
    const sqrtW = Math.ceil(Math.sqrt(area))
    tryRange(sqrtW, sqrtW, 4)
    const denseEnd = Math.min(packingLimit, Math.max(minimumWidth + 256, align4(sqrtW * 1.5)))
    tryRange(minimumWidth, denseEnd, 64)
    if (denseEnd < packingLimit) tryRange(denseEnd + 128, packingLimit, 256)
    if (bestW < 0) tryRange(minimumWidth, packingLimit, 4)
    else if (bestArea > area * 1.03) tryRange(bestW - 8, bestW + 8, 4)
  }
  return packShelves(probeGlyphs, bestW > 0 ? bestW : packingLimit, packingLimit)
}

/** Keep known colour slots on the band and probe only unclassified glyphs. */
export function colorCandidates(
  measured: readonly MeasuredGlyph[],
  previous: ReadonlyMap<string, GlyphSlot> | undefined,
  owner: object,
): MeasuredGlyph[] {
  const tested: MeasuredGlyph[] = []
  const confirmed = takeConfirmedColorKeys(owner)
  for (const glyph of measured) {
    if ((glyph.flags! & 4) === 0) continue
    const { key, shape } = glyph.request
    const known = shape
      ? undefined
      : (previous?.get(key)?.color ?? (confirmed?.has(key) ? true : undefined))
    glyph.flags = known === false ? 2 : 1
    if (!shape && known === undefined) tested.push(glyph)
  }
  return tested
}

function copyBandPair(
  dark: Uint8ClampedArray,
  light: Uint8ClampedArray,
  scratchWidth: number,
  black: Uint8ClampedArray,
  white: Uint8ClampedArray,
  dstWidth: number,
  band: readonly MeasuredGlyph[],
  scratchPos: Int32Array,
  bandTop: number,
): void {
  if (
    (dark.byteOffset & 3) === 0 &&
    (light.byteOffset & 3) === 0 &&
    (black.byteOffset & 3) === 0 &&
    (white.byteOffset & 3) === 0
  ) {
    const dark32 = new Uint32Array(dark.buffer, dark.byteOffset, dark.byteLength >>> 2)
    const light32 = new Uint32Array(light.buffer, light.byteOffset, light.byteLength >>> 2)
    const black32 = new Uint32Array(black.buffer, black.byteOffset, black.byteLength >>> 2)
    const white32 = new Uint32Array(white.buffer, white.byteOffset, white.byteLength >>> 2)
    for (let i = 0; i < band.length; i++) {
      const g = band[i]!
      const gw = g.width
      let sOff = scratchPos[i * 2 + 1]! * scratchWidth + scratchPos[i * 2]!
      let dOff = (g.y - bandTop) * dstWidth + g.x
      for (let r = 0; r < g.height; r++) {
        black32.set(dark32.subarray(sOff, sOff + gw), dOff)
        white32.set(light32.subarray(sOff, sOff + gw), dOff)
        sOff += scratchWidth
        dOff += dstWidth
      }
    }
    return
  }
  const srcStride = scratchWidth * 4
  const dstStride = dstWidth * 4
  for (let i = 0; i < band.length; i++) {
    const g = band[i]!
    const rowBytes = g.width * 4
    let sOff = scratchPos[i * 2 + 1]! * srcStride + scratchPos[i * 2]! * 4
    let dOff = (g.y - bandTop) * dstStride + g.x * 4
    for (let r = 0; r < g.height; r++) {
      black.set(dark.subarray(sOff, sOff + rowBytes), dOff)
      white.set(light.subarray(sOff, sOff + rowBytes), dOff)
      sOff += srcStride
      dOff += dstStride
    }
  }
}

function scaleProbeGlyphs(tested: readonly MeasuredGlyph[], probeScale: number): MeasuredGlyph[] {
  const scaledFonts = new Map<GlyphRequest['font'], GlyphRequest['font']>()
  return tested.map((glyph) => {
    let font = scaledFonts.get(glyph.request.font)
    if (!font) {
      font = scaleFont(glyph.request.font, probeScale)
      scaledFonts.set(glyph.request.font, font)
    }
    const planeX0 = Math.floor(glyph.planeX0 * probeScale) - 1
    const planeY0 = Math.floor(glyph.planeY0 * probeScale) - 1
    const planeX1 = Math.ceil(glyph.planeX1 * probeScale) + 1
    const planeY1 = Math.ceil(glyph.planeY1 * probeScale) + 1
    return {
      ...glyph,
      request: { ...glyph.request, font },
      width: Math.max(2, planeX1 - planeX0 + 2),
      height: Math.max(2, planeY1 - planeY0 + 2),
      planeX0,
      planeY0,
      planeX1,
      planeY1,
      descent: glyph.descent * probeScale,
      advance: glyph.advance * probeScale,
      drawOffsetX: glyph.drawOffsetX * probeScale,
    }
  })
}

type RasterPainter = ReturnType<typeof glyphPainter>
type InitCanvasFn = (
  readBack: boolean,
  width?: number,
  height?: number,
) => readonly [HTMLCanvasElement, CanvasRenderingContext2D, RasterPainter]

/**
 * One probe and its eventual colour band share the scratch canvas and pixel buffers.
 * The caller owns this handle before the first draw so its finally covers failed readbacks too.
 */
export function createColorRaster(
  options: RasterizeOptions,
  bakeSize: number,
  padding: number,
  gpuUpload: boolean,
  mockedCanvas: boolean,
  initCanvas: InitCanvasFn,
) {
  const willReadFrequently = !gpuUpload
  let scratch: PackedGlyphs | null = null
  let scratchPos: Int32Array | undefined
  let downscaleProbe = false
  let dark: Uint8ClampedArray | undefined
  let light: Uint8ClampedArray | undefined
  let bandCanvas: HTMLCanvasElement | null = null
  let bandContext: CanvasRenderingContext2D | null = null
  let bandPainter: RasterPainter | undefined
  let testedPassed = 0
  const releaseBandCanvas = (): void => {
    if (!bandCanvas) return
    releaseCanvas(bandCanvas)
    bandCanvas = null
    bandContext = null
    bandPainter = undefined
  }

  function probe(
    tested: MeasuredGlyph[],
    measuredCount: number,
    packingLimit: number,
    ensureMainCanvas: () => void,
    getMain: () => readonly [
      HTMLCanvasElement | null,
      CanvasRenderingContext2D | null,
      RasterPainter | undefined,
    ],
  ): void | Promise<void> {
    downscaleProbe =
      tested.length > 0 &&
      measuredCount > tested.length &&
      bakeSize > PROBE_BAKE_SIZE &&
      !tested.some((g) => g.request.shaping !== undefined) &&
      !tested.every((g) => isEmojiGrapheme(g.request.character)) &&
      !mockedCanvas
    const probeGlyphs = downscaleProbe
      ? scaleProbeGlyphs(tested, PROBE_BAKE_SIZE / bakeSize)
      : tested
    scratch = packProbeShelves(probeGlyphs, packingLimit)
    if (scratch) {
      const sw = scratch.width
      const sh = scratch.height
      if (!willReadFrequently) {
        ;[bandCanvas, bandContext, bandPainter] = initCanvas(true)
      } else ensureMainCanvas()
      const [mainCanvas, mainContext, mainPainter] = getMain()
      const targetCanvas = bandCanvas ?? mainCanvas!
      const targetResized = targetCanvas.width !== sw || targetCanvas.height !== sh
      targetCanvas.width = sw
      targetCanvas.height = sh
      const targetContext = bandContext ?? mainContext!
      const targetPainter = bandPainter ?? mainPainter!
      targetPainter.reset()
      if (!targetResized) targetContext.clearRect(0, 0, sw, sh)
      const probePass = (fill: string) => {
        for (const glyph of probeGlyphs) targetPainter.draw(glyph, false, fill)
        return targetContext.getImageData(0, 0, sw, sh).data
      }
      const finish = (): void => {
        targetContext.clearRect(0, 0, sw, sh)
        light = probePass('#fff')
        const probeColored = classifyColorBandSlots(light, dark!, sw, probeGlyphs)
        for (let i = 0; i < probeGlyphs.length; i++) {
          if (probeColored[i]) testedPassed++
          else tested[i]!.flags = 2
        }
      }
      dark = probePass('#000')
      if (options.yieldColorProbe) return options.yieldColorProbe().then(finish)
      finish()
    }
  }

  let widestBand = 0
  let tallestBand = 0
  // Capture full-resolution probe positions before the final packing moves the glyphs.
  function plan(band: readonly MeasuredGlyph[], hasText: boolean, hasShapes: boolean): void {
    if (!band.length) releaseBandCanvas()
    if (hasShapes) return
    if (options.appendable === 'headroom' && hasText) {
      for (const glyph of band) {
        if (glyph.width > widestBand) widestBand = glyph.width
        if (glyph.height > tallestBand) tallestBand = glyph.height
      }
    }

    if (!downscaleProbe && scratch && testedPassed === band.length) {
      scratchPos = new Int32Array(band.length * 2)
      for (let i = 0; i < band.length; i++) {
        scratchPos[i * 2] = band[i]!.x
        scratchPos[i * 2 + 1] = band[i]!.y
      }
    }
  }

  // Reserve four colour slots per row and room for an appended band where possible.
  function search(
    runSearch: (minWidth: number, maxHeight: number) => PackedGlyphs | null,
    widestGlyph: number,
    minHeight: number,
    limit: number,
  ): PackedGlyphs | null {
    if (!widestBand) return null
    return runSearch(
      Math.max(widestGlyph, 4 * widestBand),
      Math.max(minHeight, Math.floor((limit - align4(tallestBand)) * 0.8)),
    )
  }

  function reserve(band: readonly MeasuredGlyph[], best: PackedGlyphs, packingLimit: number): void {
    if (!widestBand) return
    best.width = Math.min(packingLimit, Math.max(best.width, align4(4 * widestBand)))
    const bandUsed = best.height - topOf(band)
    const bandRoom = Math.min(
      packingLimit - best.height,
      align4(Math.max(tallestBand, Math.ceil(bandUsed / 2))),
    )
    if (bandRoom > 0) best.height += bandRoom
  }

  function matches(band: readonly MeasuredGlyph[], best: PackedGlyphs): boolean {
    if (!scratchPos || best.width !== scratch!.width || best.height !== scratch!.height)
      return false
    for (let i = 0; i < band.length; i++) {
      if (band[i]!.x !== scratchPos[i * 2] || band[i]!.y !== scratchPos[i * 2 + 1]) return false
    }
    return true
  }

  function draw(
    band: MeasuredGlyph[],
    cw: number,
    ch: number,
    reuseScratch: boolean,
    canvas: HTMLCanvasElement,
    context: CanvasRenderingContext2D,
    painter: RasterPainter,
    glyphSlots: Map<string, GlyphSlot>,
    drawMonochrome: (skipBand: boolean) => void,
  ): RasterColorBand | undefined {
    const bandTop = topOf(band)
    const bandHeight = ch - bandTop
    let bandUsed = bandHeight
    if (options.appendable === 'headroom') {
      let maxBandBottom = bandTop
      for (const glyph of band) {
        const b = glyph.y + glyph.height
        if (b > maxBandBottom) maxBandBottom = b
      }
      bandUsed = Math.min(bandHeight, Math.max(1, maxBandBottom - bandTop))
    }
    const deferBleed = options.deferColorBleed === true && padding > 0 && cw * bandUsed >= 131_072
    const bleedHeight = deferBleed ? bandHeight : bandUsed
    const cpuPixelRead = !gpuUpload && !deferBleed
    const useCopy = Boolean(scratchPos && dark && light && !mockedCanvas)
    const skipBandDraw = !willReadFrequently || (useCopy && cpuPixelRead)
    let black: Uint8ClampedArray | undefined
    let white: Uint8ClampedArray | undefined
    if (reuseScratch) {
      if (!willReadFrequently) {
        context.drawImage(bandCanvas!, 0, bandTop)
        releaseBandCanvas()
      }
      black = dark
      white = light
    } else {
      if (!skipBandDraw) {
        for (const glyph of band) painter.draw(glyph, false, '#000')
        black = context.getImageData(0, bandTop, cw, bleedHeight).data
        context.clearRect(0, bandTop, cw, bleedHeight)
      }
      drawMonochrome(skipBandDraw)
      if (skipBandDraw) {
        if (!bandCanvas && !(useCopy && cpuPixelRead)) {
          ;[bandCanvas, bandContext, bandPainter] = initCanvas(true)
        }
        if (
          useCopy &&
          (cpuPixelRead ||
            (typeof ImageData === 'function' && typeof bandContext!.putImageData === 'function'))
        ) {
          black = new Uint8ClampedArray(cw * bleedHeight * 4)
          white = new Uint8ClampedArray(cw * bleedHeight * 4)
          copyBandPair(dark!, light!, scratch!.width, black, white, cw, band, scratchPos!, bandTop)
          if (!cpuPixelRead) {
            bandCanvas!.width = cw
            bandCanvas!.height = bleedHeight
            bandPainter!.reset()
            bandContext!.putImageData(
              new ImageData(white as Uint8ClampedArray<ArrayBuffer>, cw, bleedHeight),
              0,
              0,
            )
          }
        } else {
          const bandResized = bandCanvas!.width !== cw || bandCanvas!.height !== bleedHeight
          bandCanvas!.width = cw
          bandCanvas!.height = bleedHeight
          bandPainter!.reset()
          if (!bandResized) bandContext!.clearRect(0, 0, cw, bleedHeight)
          const drawBandPass = (fill: string): Uint8ClampedArray => {
            for (const glyph of band) bandPainter!.draw(glyph, false, fill, -bandTop)
            return bandContext!.getImageData(0, 0, cw, bleedHeight).data
          }
          black = drawBandPass('#000')
          bandContext!.clearRect(0, 0, cw, bleedHeight)
          white = drawBandPass('#fff')
        }
        if (!cpuPixelRead) context.drawImage(bandCanvas!, 0, bandTop)
        releaseBandCanvas()
      } else if (black) {
        if (cpuPixelRead) {
          const full = context.getImageData(0, 0, cw, ch).data
          white = bandTop === 0 && bleedHeight === ch ? full : full.subarray(bandTop * cw * 4)
          rasterRgbaCache.set(canvas, full)
        } else {
          white = context.getImageData(0, bandTop, cw, bleedHeight).data
        }
      }
    }
    if (!black || !white) return undefined
    const bandSlots = band.map((glyph) => ({
      x: glyph.x,
      y: glyph.y - bandTop,
      width: glyph.width,
      height: glyph.height,
    }))
    const opacity =
      options.splitOpacity === false
        ? undefined
        : splitOpacity(white, black, cw, bandHeight, padding, bandSlots)
    if (opacity && !cpuPixelRead) {
      context.putImageData(
        new ImageData(white as Uint8ClampedArray<ArrayBuffer>, cw, bleedHeight),
        0,
        bandTop,
      )
    }
    const encoded = deferBleed
      ? undefined
      : encodeColorBand(white, black, cw, bleedHeight, padding, bandSlots)
    const colored = encoded ? encoded.colored : classifyColorBandSlots(white, black, cw, bandSlots)
    for (let i = 0; i < band.length; i++) {
      const glyph = band[i]!
      glyphSlots.set(
        glyph.request.key,
        slotOf(glyph, padding, bakeSize, cw, ch, true, false, colored[i]),
      )
    }
    let deferredBleed = false
    let colorBand: RasterColorBand | undefined
    if (opacity || colored.some(Boolean)) {
      let bandData: Uint8Array
      if (encoded) {
        bandData = encoded.data
        if (bleedHeight < bandHeight) {
          bandData = new Uint8Array(cw * bandHeight * 4)
          bandData.set(encoded.data)
        }
      } else {
        deferredBleed = true
        bandData = new Uint8Array(cw * bandHeight * 4)
        const encodeFn = encodeColorBand
        registerDeferredColorBleed(bandData, {
          white,
          black,
          width: cw,
          height: bandHeight,
          pxRange: padding,
          applyCpu: () => {
            bandData.set(encodeFn(white, black, cw, bandHeight, padding, []).data)
          },
        })
      }
      colorBand = {
        top: bandTop,
        height: bandHeight,
        data: bandData,
        ...(opacity ? { opacity } : {}),
      }
    }
    if (!rasterRgbaCache.has(canvas) && !deferredBleed) {
      if (cpuPixelRead) {
        // The canvas has no copied emoji on it. All its rows are kept here, those left free for
        // later emoji too, and in two parts: a worker may take a joined copy and then fail.
        let bottom = white
        if (bleedHeight < bandHeight) {
          bottom = new Uint8ClampedArray(cw * bandHeight * 4)
          bottom.set(white)
        }
        rasterRgbaCache.set(canvas, {
          top:
            bandTop > 0 ? context.getImageData(0, 0, cw, bandTop).data : new Uint8ClampedArray(0),
          bottom,
        })
      } else if (bandTop === 0 && bleedHeight === ch) rasterRgbaCache.set(canvas, white)
    }
    return colorBand
  }

  return {
    probe,
    plan,
    search,
    reserve,
    matches,
    draw,
    releaseBandCanvas,
    get hasScratch() {
      return !!scratch
    },
  }
}
