import {
  Box2,
  DataTexture,
  RedFormat,
  RGBAFormat,
  UnsignedByteType,
  Vector2,
  type Texture,
  type WebGPURenderer,
} from 'three/webgpu'

import type { DomSdfOptions, GlyphRequest, SdfAtlas } from '../types.js'
import type * as BrowserShapingModule from '../dom/browserShaping.js'
import { allFontsLoaded, createSharedMeasureContext } from '../dom/fontCanvas.js'
import { atlasBaseMap, atlasRootOf } from '../dom/markup.js'
import type * as ColorGlyphsModule from './colorGlyphs.js'
import type * as CpuSdfModule from './cpuSdf.js'
import type { AtlasGpuTexture } from './gpuAtlas.js'
import { encodeGpuAtlasPatch } from './gpuPatch.js'
import {
  appendCursors,
  createCanvas,
  glyphPainter,
  isColorCandidate,
  measureGlyph,
  packShelves,
  slotOf,
  waitForFonts,
  type MeasuredGlyph,
} from './rasterize.js'

/**
 * A larger patch is left to a full rebuild, which spreads its work better: the patch's exact
 * transform runs on the page's thread, where 2^18 texels (about twenty 96 px glyphs) take a
 * few milliseconds.
 */
const scratchCpuCanvases = new WeakMap<Document, HTMLCanvasElement>()
const scratchGpuCanvases = new WeakMap<Document, HTMLCanvasElement>()
const EMPTY_RUNS: Run[] = []
let cachedColorMod: typeof ColorGlyphsModule | undefined
let cachedCpuMod: typeof CpuSdfModule | undefined

const nativeCanvasCache = new WeakMap<
  Document,
  { readonly ctor: unknown; readonly fn: unknown; readonly value: boolean }
>()

function isNativeCanvas(document: Document): boolean {
  const view = document.defaultView
  if (!view) return false
  const ctor = view.HTMLCanvasElement
  const fn: unknown = Object.getOwnPropertyDescriptor(ctor.prototype, 'getContext')?.value
  const cached = nativeCanvasCache.get(document)
  if (cached?.ctor === ctor && cached.fn === fn) return cached.value
  const value =
    typeof fn === 'function' &&
    !('mock' in fn) &&
    Function.prototype.toString.call(ctor).includes('[native')
  nativeCanvasCache.set(document, { ctor, fn, value })
  return value
}

const PATCH_TEXELS = 1 << 18
const DIRECT_GPU_PATCH_TEXELS = 24_576
const SCRATCH_ALIGN = 64

// Compiled from `gustavson_v7.wat` via `wasm-as` + `wasm-opt -Oz --converge` (WebAssembly 1.0 MVP).
// Imports `e.m` (WebAssembly.Memory), exports `e(w, h, r, maxD, invRange)` writing SDF bytes at 0..w*h.
const GUSTAVSON_WASM_B64 =
  'AGFzbQEAAAABFQNgAn9/AX9gA39/fwBgBX9/f399AAIIAQFlAW0CAAEDBAMAAQIHBQEBZQACCrUIAxQAIAEgACAAIAFKG0EAIABBAE4bCx0AA0AgACABSQRAIAAgAjYCACAAQQRqIQAMAQsLC/8HAhh/CH0gAEEBayERIAFBAWshEiAAQQJ0IQ8gACABbCIXQQJ0IRMgF0EDdCIQIABBBHRqIRggEyAQIAMgA2wiGRABA0AgASALSgRAIAsgD2whG0EAIQ5BACEDA0AgACADSgRAAkAgGyADQQJ0ai0AAyIIRQ0AQYABIQxBACENQQAhCkEAIRRBACEVQQAhFkEAIQVBfyEGA0AgBkEBTARAIAYgC2ogEhAAIA9sIRxBfyEHA0AgB0EBTARAIAYgB3IEQCAcIAMgB2ogERAAQQJ0ai0AAyIJIAxxIQwgCSANciENIAogCUEBanIhCiAHIAlsIRogBgRAIBQgGmohFAUgFSAaaiEVCyAGIAlsIQkgBwRAIAkgFmohFgUgBSAJaiEFCwsgB0EBaiEHDAELCyAGQQFqIQYMAQsLIAwgDUGAAXFFIAhBgAFPIgYbDQAgCEH/AUkgFLIgFbJD8wS1P5SSIiAgIJQgFrIgBbJD8wS1P5SSIiEgIZSSkSIdQwAAzEJgcQR9ICCLIh8gIYsiI5cgHZUhHiAIs0MAAH9DlSIiQwAAAD9dIQUgIkMAAIA/ICKTIAUbIiQgHyAjliAdlSIfQwAAAD+UIB6VXQR9IB4gH5JDAAAAP5QgHiAekiAfICSUlEMAAAAAl5GTIh4gHowgBRsFQwAAAD8gIpMgHpQLQwAAAEOUIB2VBSAGRSAKQf4BcXINAUMAAIDCIB2VQwAAAAAgCEH/AUYgHUMAAAAAXnEbCyEdICAgHZSQqCEJICEgHZSQqCEGIA5FBEAgECAYIBkQAUEBIQ4LIAYgBmwhDCAQIAMgAmsgERAAIgdBBHRqIQUgECACIANqIBEQAEEEdGohDSADIAdrQQd0IQcDQCAFIA1NBEAgByAJaiIIIAhsIAxqIgogBSgCAEgEQCAFIAo2AgAgBSAINgIEIAUgBjYCCAsgBUEQaiEFIAdBgAFrIQcMAQsLCyADQQFqIQMMAQsLIA4EQCALIAJrIBIQACEIIAIgC2ogEhAAIAhrIA9sIQkgECEFIBMgCCAPbGohAwNAIAUgGEkEQCAFKAIAIBlIBEAgBSgCBCIGIAZsIQ4gBSgCCCEMIAsgCGtBB3QhByAJIAMiBmohDQNAIAYgDU0EQCAOIAcgDGoiCiAKbGoiCiAGKAIASARAIAYgCjYCAAsgB0GAAWshByAGIA9qIQYMAQsLCyAFQRBqIQUgA0EEaiEDDAELCwsgC0EBaiELDAELC0EAIQEDQCABIBdJBEAgASABQQJ0IgAgE2ooAgCykSAEIASMIAAtAANBgAFPG5RDAAAAP5JDAAAAAJdDAACAP5ZDAAB/Q5RDAAAAP5KoOgAAIAFBAWohAQwBCwsL'

type GustavsonWasmFn = (w: number, h: number, r: number, maxD: number, invRange: number) => void
let gpWasmFailed = false
let gpWasmMem: WebAssembly.Memory | null = null
let gpWasmFn: GustavsonWasmFn | null = null

function getGustavsonWasm(neededPages: number): GustavsonWasmFn | null {
  if (
    gpWasmFailed ||
    neededPages > 1024 ||
    typeof WebAssembly === 'undefined' ||
    typeof atob !== 'function'
  )
    return null
  try {
    if (!gpWasmMem || !gpWasmFn) {
      const bin = atob(GUSTAVSON_WASM_B64)
      const bytes = new Uint8Array(bin.length)
      for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i)
      gpWasmMem = new WebAssembly.Memory({ initial: Math.max(4, neededPages), maximum: 1024 })
      gpWasmFn = new WebAssembly.Instance(new WebAssembly.Module(bytes), {
        e: { m: gpWasmMem },
      }).exports['e'] as GustavsonWasmFn
    } else {
      const cur = gpWasmMem.buffer.byteLength >>> 16
      if (neededPages > cur) gpWasmMem.grow(neededPages - cur)
    }
    return gpWasmFn
  } catch {
    gpWasmFailed = true
    gpWasmMem = gpWasmFn = null
    return null
  }
}

/**
 * @internal Exact-match WASM encoder for small monochrome patches into a live GPU SDF atlas,
 * matching `jfaWgslCore.ts`'s Scharr/Sobel + Gustavson sub-pixel seeding and separable radius-<=7
 * 2D Euclidean distance math so `queue.writeTexture` replaces `copyExternalImageToTexture` +
 * GPU compute without visual or ink-weight drift. Returns `null` if WebAssembly is unavailable.
 */
export function encodeGustavsonSdfPatch(
  rgba: Uint8ClampedArray,
  w: number,
  h: number,
  pxRange: number,
): Uint8Array | null {
  const n = w * h
  const fn = getGustavsonWasm(Math.max(1, Math.ceil((n * 8 + w * 16) / 65_536)))
  if (!fn || !gpWasmMem) return null
  const mem = new Uint8Array(gpWasmMem.buffer)
  mem.set(rgba, 0)
  fn(
    w,
    h,
    Math.max(1, Math.min(7, Math.ceil(pxRange * 0.5) + 1)),
    Math.ceil(64 * pxRange) + 2,
    0.0078125 / pxRange,
  )
  return mem.slice(0, n)
}

function alignScratch(value: number): number {
  return Math.ceil(value / SCRATCH_ALIGN) * SCRATCH_ALIGN
}

function resizeScratchCanvas(
  canvas: HTMLCanvasElement,
  context: CanvasRenderingContext2D,
  painter: { reset(): void },
  targetWidth: number,
  targetHeight: number,
  nativeScratch: boolean,
  freshCanvas = false,
): boolean {
  if (!nativeScratch) {
    const sameSize = canvas.width === targetWidth && canvas.height === targetHeight
    canvas.width = targetWidth
    canvas.height = targetHeight
    painter.reset()
    return !sameSize
  }
  const desiredWidth = alignScratch(targetWidth)
  const desiredHeight = alignScratch(targetHeight)
  let resized = false
  const curPixels = canvas.width * canvas.height
  const shrink = curPixels > PATCH_TEXELS && curPixels > desiredWidth * desiredHeight * 4
  if (shrink || canvas.width < desiredWidth) {
    canvas.width = desiredWidth
    resized = true
  }
  if (shrink || canvas.height < desiredHeight) {
    canvas.height = desiredHeight
    resized = true
  }
  if (resized) painter.reset()
  else if (!freshCanvas) context.clearRect(0, 0, targetWidth, targetHeight)
  return resized
}

/** The new glyphs of one atlas row and where they go: never a box that spans two rows. */
interface Run {
  readonly x: number
  readonly y: number
  /** First row of the run on the patch canvas, where the runs are stacked. */
  readonly top: number
  width: number
  height: number
  readonly glyphs: MeasuredGlyph[]
}

interface ShelfState {
  x: number
  y: number
  rowHeight: number
}

function packShelfRuns(
  glyphs: readonly MeasuredGlyph[],
  atlasWidth: number,
  bottom: number,
  state: ShelfState,
  runs: Run[],
  startTop: number,
): { patchWidth: number; patchHeight: number } | null {
  let { x, y, rowHeight } = state
  let currentRun: Run | undefined
  let patchWidth = 0
  let patchHeight = 0
  for (const glyph of glyphs) {
    if (x + glyph.width > atlasWidth) {
      x = 0
      y += rowHeight
      rowHeight = 0
    }
    if (glyph.width > atlasWidth || y + glyph.height > bottom) return null
    if (currentRun?.y !== y) {
      if (currentRun) patchHeight += currentRun.height
      currentRun = { x, y, top: startTop + patchHeight, width: 0, height: 0, glyphs: [] }
      runs.push(currentRun)
    }
    glyph.x = x
    glyph.y = y
    currentRun.glyphs.push(glyph)
    x += glyph.width
    currentRun.width = x - currentRun.x
    if (glyph.height > currentRun.height) currentRun.height = glyph.height
    if (glyph.height > rowHeight) rowHeight = glyph.height
    if (currentRun.width > patchWidth) patchWidth = currentRun.width
  }
  if (currentRun) patchHeight += currentRun.height
  state.x = x
  state.y = y
  state.rowHeight = rowHeight
  return { patchWidth, patchHeight }
}

function copyBandPair(
  dstB: Uint8ClampedArray,
  dstW: Uint8ClampedArray,
  dw: number,
  dx: number,
  dy: number,
  srcB: Uint8ClampedArray,
  srcW: Uint8ClampedArray,
  sw: number,
  sx: number,
  sy: number,
  w: number,
  h: number,
): void {
  const rowBytes = w * 4
  for (let row = 0; row < h; row++) {
    const sOff = ((sy + row) * sw + sx) * 4
    const dOff = ((dy + row) * dw + dx) * 4
    dstB.set(srcB.subarray(sOff, sOff + rowBytes), dOff)
    dstW.set(srcW.subarray(sOff, sOff + rowBytes), dOff)
  }
}

interface ThreeBackendLike {
  get?(texture: Texture): { texture?: unknown } | undefined
  generateMipmaps?(texture: Texture): void
  device?: {
    queue?: {
      writeTexture?(
        destination: {
          texture: unknown
          mipLevel?: number
          origin?: [number, number, number]
        },
        data: Uint8Array,
        dataLayout: { offset?: number; bytesPerRow: number; rowsPerImage?: number },
        size: [number, number, number],
      ): void
    }
  }
}

function writeTextureRuns(
  queue: NonNullable<NonNullable<ThreeBackendLike['device']>['queue']>,
  texture: unknown,
  field: Uint8Array,
  patchWidth: number,
  runs: readonly Run[],
  bpp: 1 | 4,
  srcTopOffset: number,
  dstYOffset: number,
): void {
  for (const run of runs) {
    queue.writeTexture!(
      { texture, mipLevel: 0, origin: [run.x, run.y - dstYOffset, 0] },
      field,
      {
        offset: (run.top - srcTopOffset) * patchWidth * bpp,
        bytesPerRow: patchWidth * bpp,
        rowsPerImage: run.height,
      },
      [run.width, run.height, 1],
    )
  }
}

/** @internal */
export function applyDataTextureRuns(
  renderer: WebGPURenderer,
  target: Texture & { mipmapsAutoUpdate?: boolean },
  field: Uint8Array,
  patchWidth: number,
  patchHeight: number,
  runs: readonly Run[],
  bpp: 1 | 4,
  srcTopOffset: number,
  dstWidth: number,
  dstHeight: number,
  dstYOffset: number,
): boolean {
  const image = target.image as { data?: unknown } | null
  const bytes =
    image?.data instanceof Uint8Array && image.data.length === dstWidth * dstHeight * bpp
      ? image.data
      : undefined
  if (bytes) {
    if (
      runs.length === 1 &&
      runs[0]!.x === 0 &&
      runs[0]!.width === dstWidth &&
      runs[0]!.top === srcTopOffset
    ) {
      bytes.set(field, (runs[0]!.y - dstYOffset) * dstWidth * bpp)
    } else {
      for (const run of runs) {
        const rowBytes = run.width * bpp
        for (let row = 0; row < run.height; row++) {
          const from = (run.top - srcTopOffset + row) * patchWidth * bpp
          bytes.set(
            field.subarray(from, from + rowBytes),
            ((run.y - dstYOffset + row) * dstWidth + run.x) * bpp,
          )
        }
      }
    }
  }
  const backend = (renderer as unknown as { backend?: ThreeBackendLike }).backend
  const targetGpu = backend?.get?.(target)?.texture
  const queue = backend?.device?.queue
  if (targetGpu && typeof queue?.writeTexture === 'function') {
    try {
      writeTextureRuns(queue, targetGpu, field, patchWidth, runs, bpp, srcTopOffset, dstYOffset)
      if (target.generateMipmaps) backend.generateMipmaps?.(target)
      return true
    } catch {
      if (!bytes) return false
      target.needsUpdate = true
      return true
    }
  }
  if ((backend || typeof renderer.copyTextureToTexture !== 'function') && !targetGpu && bytes) {
    target.needsUpdate = true
    return true
  }
  const patch = new DataTexture(
    field,
    patchWidth,
    patchHeight,
    bpp === 4 ? RGBAFormat : RedFormat,
    UnsignedByteType,
  )
  patch.needsUpdate = true
  const autoMipmaps = target.mipmapsAutoUpdate
  try {
    runs.forEach((run, index) => {
      // Each copy regenerates the whole mip chain: only the last needs to.
      if (autoMipmaps) target.mipmapsAutoUpdate = index === runs.length - 1
      renderer.copyTextureToTexture(
        patch,
        target,
        new Box2(
          new Vector2(0, run.top - srcTopOffset),
          new Vector2(run.width, run.top - srcTopOffset + run.height),
        ),
        new Vector2(run.x, run.y - dstYOffset),
      )
    })
    return true
  } catch {
    // A renderer that cannot copy between textures uploads the atlas's bytes again, whole.
    if (!bytes) return false
    target.needsUpdate = true
    return true
  } finally {
    if (autoMipmaps) target.mipmapsAutoUpdate = true
    patch.dispose()
  }
}

/**
 * @internal Draws the text glyphs of a `capture` that `atlas` lacks into the free text rows of
 * its live texture, so a rebuild keeps the texture and every material that samples it. Only
 * the new glyphs are measured and drawn, row by row of the atlas, on one small canvas, by the
 * full build's rules and slot formulas (`glyphPainter`, `slotOf`). Their distance field comes
 * from the atlas's own encoder, a jump flood of the patch alone for a GPU atlas and the exact
 * transform for a CPU one, so the new slots hold the bytes a full build would give them; each
 * row's box is then copied into the texture, whose mipmaps three regenerates, and a CPU
 * atlas's bytes follow.
 *
 * Resolves with the next wrapper: the same texture, colour layer, shape rows and `dispose`,
 * with the old slots and the new ones; its own cursor is recorded under its glyph map, so it
 * becomes the live one only when the caller commits that wrapper. Slots the capture no longer
 * uses stay in the texture until the next full build compacts it. Resolves `null`, having
 * written nothing the caller must undo, when the caller must rebuild in full instead: a shape,
 * a glyph that classifies as colour, an atlas without a cursor or with a lowered adaptive bake
 * size, a patch past its texel budget, or glyphs that do not fit. What an aborted patch already
 * copied lies in rows no slot samples, and the next patch overwrites it.
 */
export async function appendGlyphs(
  renderer: WebGPURenderer,
  document: Document,
  atlas: SdfAtlas,
  capture: readonly GlyphRequest[],
  options: Pick<DomSdfOptions, 'colorGlyphs' | 'bakeSize'>,
  signal: AbortSignal,
): Promise<SdfAtlas | null> {
  const cursor = appendCursors.get(atlas.glyphs)
  const colorGlyphs = options.colorGlyphs ?? 'emoji'
  if (
    cursor?.bakeSize !== (options.bakeSize ?? 96) ||
    cursor.colorGlyphs !== colorGlyphs ||
    cursor.width !== atlas.width ||
    cursor.height !== atlas.height
  )
    return null
  const requests: GlyphRequest[] = []
  let needsShaping = false
  for (const request of capture) {
    if (atlas.glyphs.has(request.key)) continue
    if (request.shape !== undefined) return null
    if (request.shaping) needsShaping = true
    requests.push(request)
  }
  if (!requests.length) return null
  const fontsReady = allFontsLoaded(document)
  const needsCpu = atlas.mode !== 'gpu'
  const cpuEncoderPromise: Promise<typeof CpuSdfModule> | undefined = needsCpu
    ? cachedCpuMod
      ? Promise.resolve(cachedCpuMod)
      : import('./cpuSdf.js').then((m) => (cachedCpuMod = m))
    : undefined
  let shapingModule: typeof BrowserShapingModule | undefined
  if (!fontsReady || needsShaping) {
    ;[, shapingModule] = await Promise.all([
      fontsReady ? undefined : waitForFonts(document, requests, signal),
      needsShaping ? import('../dom/browserShaping.js') : undefined,
    ])
  }
  signal.throwIfAborted()
  const shaping = shapingModule?.setShapingContext
  const { width, height, bakeSize, pxRange: padding } = cursor
  const nativeScratch = isNativeCanvas(document)
  const sharedMeasure =
    nativeScratch && !needsShaping ? createSharedMeasureContext(document, true, requests) : null
  const canvasState = { fresh: false }
  let canvas: HTMLCanvasElement | undefined =
    !sharedMeasure && nativeScratch
      ? (needsCpu ? scratchCpuCanvases : scratchGpuCanvases).get(document)
      : undefined
  const ensureDrawCanvas = (useCpuCanvas = needsCpu, w = 0, h = 0): HTMLCanvasElement => {
    if (!canvas) {
      const map = useCpuCanvas ? scratchCpuCanvases : scratchGpuCanvases
      canvas = nativeScratch ? map.get(document) : undefined
      if (!canvas) {
        canvas = createCanvas(document)
        if (w > 0 && nativeScratch) {
          canvas.width = alignScratch(w)
          canvas.height = alignScratch(h)
        }
        canvasState.fresh = true
        if (nativeScratch) map.set(document, canvas)
      }
    }
    return canvas
  }
  let tempProbeCanvas: HTMLCanvasElement | undefined
  try {
    // A GPU patch reads at most a tiny candidate scratch pack and uploads the patch texture.
    let context = sharedMeasure
      ? null
      : ensureDrawCanvas(needsCpu).getContext('2d', { willReadFrequently: needsCpu })
    if (!sharedMeasure && !context) return null
    const measureContext = sharedMeasure ?? context!
    let lastFont: GlyphRequest['font'] | null = null
    const fresh: MeasuredGlyph[] = []
    let candidates: MeasuredGlyph[] | undefined
    const skipEmojiCheck = colorGlyphs !== 'none'
    let area = 0
    for (const request of requests) {
      const candidate = isColorCandidate(request, colorGlyphs)
      const glyph = measureGlyph(
        measureContext,
        request,
        padding,
        shaping,
        candidate,
        lastFont,
        skipEmojiCheck,
        cursor.trimSideBearings,
      )
      lastFont = request.font
      fresh.push(glyph)
      if (candidate) (candidates ??= []).push(glyph)
      area += glyph.width * glyph.height
    }
    if (area > PATCH_TEXELS) return null
    if (fresh.length > 1) {
      fresh.sort(
        (a, b) =>
          b.height - a.height ||
          b.width - a.width ||
          (a.request.key < b.request.key ? -1 : a.request.key > b.request.key ? 1 : 0),
      )
    }
    let painter: ReturnType<typeof glyphPainter> | undefined
    const getPainter = (useCpuCanvas = needsCpu, w = 0, h = 0) => {
      if (!context) {
        context = ensureDrawCanvas(useCpuCanvas, w, h).getContext('2d', {
          willReadFrequently: useCpuCanvas,
        })
        if (!context) return null
      }
      return (painter ??= glyphPainter(context, shaping, signal))
    }
    let usedMainForCandidates = false
    let colorMod: typeof ColorGlyphsModule | undefined
    let probeDark: Uint8ClampedArray | undefined
    let probeLight: Uint8ClampedArray | undefined
    let probeWidth = 0
    let probeHeight = 0
    let colorSrcPos: Int32Array | undefined
    let textFresh: MeasuredGlyph[] = fresh
    const colorFresh: MeasuredGlyph[] = []
    let probeCanvasForSingleEmoji: HTMLCanvasElement | undefined
    if (candidates) {
      const scratch = packShelves(candidates, width, 1 << 14)
      if (!scratch) return null
      probeWidth = scratch.width
      probeHeight = scratch.height
      colorMod = cachedColorMod ?? (cachedColorMod = await import('./colorGlyphs.js'))
      signal.throwIfAborted()
      let probeCanvas: HTMLCanvasElement
      let probeContext: CanvasRenderingContext2D
      let probePainter: ReturnType<typeof glyphPainter>
      let probeFresh: boolean
      if (!needsCpu) {
        probeCanvas =
          (nativeScratch ? scratchCpuCanvases.get(document) : undefined) ?? createCanvas(document)
        probeFresh = probeCanvas !== scratchCpuCanvases.get(document)
        if (nativeScratch && probeFresh) scratchCpuCanvases.set(document, probeCanvas)
        if (!nativeScratch) tempProbeCanvas = probeCanvas
        const ctx = probeCanvas.getContext('2d', { willReadFrequently: true })
        if (!ctx) return null
        probeContext = ctx
        probePainter = glyphPainter(ctx, shaping, signal)
      } else {
        const p = getPainter()
        if (!p) return null
        probeCanvas = canvas!
        probeContext = context!
        probePainter = p
        probeFresh = canvasState.fresh
        usedMainForCandidates = true
      }
      const probeResized = resizeScratchCanvas(
        probeCanvas,
        probeContext,
        probePainter,
        probeWidth,
        probeHeight,
        nativeScratch,
        probeFresh,
      )
      const paint = (fill: string, clear: boolean): Uint8ClampedArray => {
        if (clear) probeContext.clearRect(0, 0, probeWidth, probeHeight)
        for (const glyph of candidates) probePainter.draw(glyph, false, fill)
        return probeContext.getImageData(0, 0, probeWidth, probeHeight).data
      }
      probeDark = paint('#000', !probeResized && !probeFresh)
      probeLight = paint('#fff', true)
      if (!nativeScratch && tempProbeCanvas) {
        tempProbeCanvas.width = 0
        tempProbeCanvas.height = 0
        tempProbeCanvas.remove()
        tempProbeCanvas = undefined
      } else if (nativeScratch && !needsCpu) {
        probeCanvasForSingleEmoji = probeCanvas
      }
      for (const glyph of candidates) {
        if (colorMod.slotHasColor(probeLight, probeDark, probeWidth, glyph)) {
          glyph.flags = (glyph.flags ?? 0) | 1 | 4
          colorFresh.push(glyph)
        } else {
          glyph.flags = (glyph.flags ?? 0) | 2
        }
      }
      if (colorFresh.length) {
        if (!cursor.band || !atlas.colorLayer) {
          colorMod.rememberConfirmedColorKeys(
            atlas,
            colorFresh.map((g) => g.request.key),
          )
          return null
        }
        colorSrcPos = new Int32Array(colorFresh.length * 2)
        for (let i = 0; i < colorFresh.length; i++) {
          colorSrcPos[i * 2] = colorFresh[i]!.x
          colorSrcPos[i * 2 + 1] = colorFresh[i]!.y
        }
        textFresh = []
        for (const glyph of fresh) {
          if ((glyph.flags! & 1) === 0) textFresh.push(glyph)
        }
      }
    }

    // The full build's shelf, continued from its last text row (and colour band, if any).
    const runs: Run[] = []
    const textState: ShelfState = { x: cursor.x, y: cursor.y, rowHeight: cursor.rowHeight }
    const textPacked = textFresh.length
      ? packShelfRuns(textFresh, width, cursor.bottom, textState, runs, 0)
      : { patchWidth: 0, patchHeight: 0 }
    if (!textPacked) return null

    const colorRunStart = runs.length
    const bandState: ShelfState | undefined = cursor.band
      ? { x: cursor.band.x, y: cursor.band.y, rowHeight: cursor.band.rowHeight }
      : undefined
    const colorPacked =
      colorFresh.length && bandState
        ? packShelfRuns(
            colorFresh,
            width,
            cursor.band!.bottom,
            bandState,
            runs,
            textPacked.patchHeight,
          )
        : { patchWidth: 0, patchHeight: 0 }
    if (!colorPacked) return null

    const patchWidth = Math.max(textPacked.patchWidth, colorPacked.patchWidth)
    const patchHeight = textPacked.patchHeight + colorPacked.patchHeight
    if (patchWidth * patchHeight > PATCH_TEXELS) return null

    let cBlack: Uint8ClampedArray | undefined
    let cWhite: Uint8ClampedArray | undefined
    const colorPatchTop = textPacked.patchHeight
    const colorPatchWidth = colorPacked.patchWidth
    const colorPatchHeight = colorPacked.patchHeight
    if (colorFresh.length && probeDark && probeLight) {
      if (
        colorFresh.length === 1 &&
        candidates?.length === 1 &&
        probeWidth === colorPatchWidth &&
        probeHeight === colorPatchHeight
      ) {
        cBlack = probeDark
        cWhite = probeLight
      } else {
        const bytes = colorPatchWidth * colorPatchHeight * 4
        cBlack = new Uint8ClampedArray(bytes)
        cWhite = new Uint8ClampedArray(bytes)
        let ci = 0
        for (let r = colorRunStart; r < runs.length; r++) {
          const run = runs[r]!
          for (const glyph of run.glyphs) {
            const sx = colorSrcPos![ci * 2]!
            const sy = colorSrcPos![ci * 2 + 1]!
            ci++
            copyBandPair(
              cBlack,
              cWhite,
              colorPatchWidth,
              glyph.x - run.x,
              glyph.y - run.y + run.top - colorPatchTop,
              probeDark,
              probeLight,
              probeWidth,
              sx,
              sy,
              glyph.width,
              glyph.height,
            )
          }
        }
      }
    }

    const target: Texture & { mipmapsAutoUpdate?: boolean; sourceTexture?: unknown } = atlas.texture
    const colorRuns = colorRunStart < runs.length ? runs.slice(colorRunStart) : EMPTY_RUNS
    const liveTarget = !needsCpu
      ? (target.sourceTexture as AtlasGpuTexture | null | undefined)
      : undefined
    const directQueue = !needsCpu
      ? (renderer as unknown as { backend?: ThreeBackendLike }).backend?.device?.queue
      : undefined
    // Small monochrome patches into a mip-free GPU atlas run exact Gustavson WASM EDT and DMA
    // straight into `liveTarget` via `queue.writeTexture`, skipping Skia snapshot + GPU compute.
    const useDirectGpuWrite =
      !context &&
      nativeScratch &&
      !colorRuns.length &&
      padding <= 12 &&
      patchWidth * patchHeight <= DIRECT_GPU_PATCH_TEXELS &&
      liveTarget?.mipLevelCount === 1 &&
      typeof directQueue?.writeTexture === 'function' &&
      getGustavsonWasm(4) !== null
    const drawPainter = getPainter(needsCpu || useDirectGpuWrite, patchWidth, patchHeight)
    if (!drawPainter) return null
    const drawCanvas = canvas!
    const drawContext = context!

    const resized = resizeScratchCanvas(
      drawCanvas,
      drawContext,
      drawPainter,
      patchWidth,
      patchHeight,
      nativeScratch,
      canvasState.fresh && !usedMainForCandidates,
    )
    if (!nativeScratch && usedMainForCandidates && !resized) {
      drawContext.clearRect(0, 0, patchWidth, patchHeight)
    }
    if (
      probeCanvasForSingleEmoji &&
      !textFresh.length &&
      colorFresh.length === 1 &&
      candidates?.length === 1 &&
      probeWidth === patchWidth &&
      probeHeight === patchHeight
    ) {
      drawContext.drawImage(probeCanvasForSingleEmoji, 0, 0)
    } else {
      for (const run of runs) {
        for (const glyph of run.glyphs) {
          const gx = glyph.x
          const gy = glyph.y
          glyph.x = gx - run.x
          glyph.y = gy - run.y + run.top
          try {
            drawPainter.draw(glyph, (glyph.flags! & 1) === 0)
          } finally {
            glyph.x = gx
            glyph.y = gy
          }
        }
      }
    }

    const colorTex = atlas.colorLayer?.texture as
      (Texture & { mipmapsAutoUpdate?: boolean; sourceTexture?: AtlasGpuTexture }) | undefined
    const liveColor = colorTex?.sourceTexture
    const encodeColorCpu = (): Uint8Array =>
      colorMod!.encodeColorBand(cWhite!, cBlack!, colorPatchWidth, colorPatchHeight, padding, [])
        .data
    const applyColorData = (field: Uint8Array): boolean =>
      applyDataTextureRuns(
        renderer,
        colorTex!,
        field,
        colorPatchWidth,
        colorPatchHeight,
        colorRuns,
        4,
        colorPatchTop,
        width,
        atlas.colorLayer!.height,
        cursor.band!.top,
      )
    const directField = useDirectGpuWrite
      ? encodeGustavsonSdfPatch(
          drawContext.getImageData(0, 0, patchWidth, patchHeight).data,
          patchWidth,
          patchHeight,
          padding,
        )
      : null
    if (directField) {
      signal.throwIfAborted()
      try {
        writeTextureRuns(directQueue!, liveTarget, directField, patchWidth, runs, 1, 0, 0)
      } catch {
        return null
      }
    } else if (!cpuEncoderPromise) {
      // A patch takes the encoder its atlas was baked with. The jump flood and the exact
      // transform disagree by up to 25/255 of the range even at the edge, so a CPU patch
      // in a GPU atlas would draw its glyphs a shade off a full build's. The patch's field
      // and its copies into the live texture go out in one submission on the device's cached
      // passes, then three regenerates the texture's mips. A device that fails here leaves
      // the full build to fall back, as `auto` does, or to throw.
      const ok = await encodeGpuAtlasPatch(
        renderer,
        target,
        { canvas: drawCanvas, width: patchWidth, height: patchHeight, pxRange: padding },
        width,
        height,
        runs,
        signal,
        colorRuns.length && liveColor && cWhite && cBlack
          ? {
              target: liveColor,
              white: cWhite,
              black: cBlack,
              width: colorPatchWidth,
              height: colorPatchHeight,
              pxRange: padding,
              bandTop: cursor.band!.top,
              colorPatchTop,
              runs: colorRuns,
              encodeCpu: encodeColorCpu,
            }
          : undefined,
      ).catch(() => false)
      if (!nativeScratch) {
        drawCanvas.width = 0
        drawCanvas.height = 0
      }
      signal.throwIfAborted()
      if (!ok) return null
      if (colorRuns.length && !liveColor && colorTex && !applyColorData(encodeColorCpu())) {
        return null
      }
      signal.throwIfAborted()
    } else {
      // A CPU atlas keeps its bytes, which a later upload sends whole: they take the patch too.
      // (`mipmapsAutoUpdate` is r187's; r186 regenerates the mipmaps after every copy.)
      const pixels = drawContext.getImageData(0, 0, patchWidth, patchHeight).data
      if (!nativeScratch) {
        drawCanvas.width = 0
        drawCanvas.height = 0
      }
      const cpuEncoder = await cpuEncoderPromise
      signal.throwIfAborted()
      const field = cpuEncoder.encodeSdfFromRgba(pixels, patchWidth, patchHeight, padding)
      const cpuColorField =
        colorRuns.length && colorMod && cWhite && cBlack ? encodeColorCpu() : undefined
      signal.throwIfAborted()

      // Everything from here on is synchronous, so a newer build cannot interleave its own patch.
      if (
        !applyDataTextureRuns(
          renderer,
          target,
          field,
          patchWidth,
          patchHeight,
          runs,
          1,
          0,
          width,
          height,
          0,
        )
      )
        return null
      if (colorRuns.length && colorTex && cpuColorField && !applyColorData(cpuColorField)) {
        return null
      }
    }

    const glyphs = new Map(atlas.glyphs)
    for (const glyph of fresh) {
      const colored = (glyph.flags! & 1) !== 0
      const slot = slotOf(
        glyph,
        padding,
        bakeSize,
        width,
        height,
        colored,
        (glyph.flags! & 2) !== 0,
        colored ? true : undefined,
      )
      glyphs.set(glyph.request.key, slot)
    }
    appendCursors.set(glyphs, {
      ...cursor,
      x: textState.x,
      y: textState.y,
      rowHeight: textState.rowHeight,
      ...(bandState && cursor.band
        ? {
            band: {
              top: cursor.band.top,
              bottom: cursor.band.bottom,
              x: bandState.x,
              y: bandState.y,
              rowHeight: bandState.rowHeight,
            },
          }
        : {}),
    })
    atlasBaseMap.set(glyphs, atlasRootOf(atlas.glyphs))
    return { ...atlas, glyphs }
  } finally {
    if (tempProbeCanvas) {
      tempProbeCanvas.width = 0
      tempProbeCanvas.height = 0
      tempProbeCanvas.remove()
    }
    if (!nativeScratch && canvas) {
      canvas.width = 0
      canvas.height = 0
      canvas.remove()
    }
  }
}
