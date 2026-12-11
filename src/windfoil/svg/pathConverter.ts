import type {
  SvgToWindfoilOptions,
  WindfoilAffine,
  WindfoilBoundingBox,
  WindfoilGlyphOutline,
  WindfoilSvgLayer,
  WindfoilSvgPaint,
  WindfoilSvgPath,
  WindfoilSvgResult,
  WindfoilSvgWarning,
} from '../../types.js'
import {
  affineNorm,
  ContourBoundsBuilder,
  emitArcCubics,
  flatBoundsAndMonotone,
  FlatContourBuilder,
  identity,
  invert,
  multiply,
  transformedFlatBounds,
} from './curves.js'
import type { PathRecord, SvgViewport, Warn } from './document.js'
import { viewportTransform } from './viewport.js'
import { streamPathData, type PathSegmentVisitor } from './pathData.js'
import { colorPaint } from './colors.js'
import { canonicalizeFlatContours } from './winding.js'

interface ContourTarget {
  move(x: number, y: number): void
  line(x: number, y: number): void
  quad(cx: number, cy: number, x: number, y: number): void
  cubic(
    r0: number,
    r1: number,
    r2: number,
    r3: number,
    r4: number,
    r5: number,
    r6: number,
    r7: number,
    tolerance: number,
  ): boolean
  close(): void
}

type InputPathRecord = WindfoilSvgPath & {
  readonly source?: string
  readonly alpha?: number
  readonly element?: Element
  readonly viewport?: readonly [number, number]
  readonly viewports?: readonly SvgViewport[]
}

let stM0 = 1,
  stM1 = 0,
  stM2 = 0,
  stM3 = 1,
  stM4 = 0,
  stM5 = 0,
  stHalfTol = 0.125,
  stX = 0,
  stY = 0,
  stSx = 0,
  stSy = 0,
  stCubics = 0,
  stArcs = 0,
  stSigmaMax = -1,
  stError: number | undefined,
  stMatrix: WindfoilAffine = identity,
  stTarget: ContourTarget | null = null,
  stWarn: Warn | null = null,
  stSource = '',
  stActive = false

function sharedPushCubic(
  p0: number,
  p1: number,
  p2: number,
  p3: number,
  p4: number,
  p5: number,
  p6: number,
  p7: number,
): void {
  const capped = stTarget!.cubic(
    stM0 * p0 + stM2 * p1 + stM4,
    stM1 * p0 + stM3 * p1 + stM5,
    stM0 * p2 + stM2 * p3 + stM4,
    stM1 * p2 + stM3 * p3 + stM5,
    stM0 * p4 + stM2 * p5 + stM4,
    stM1 * p4 + stM3 * p5 + stM5,
    stM0 * p6 + stM2 * p7 + stM4,
    stM1 * p6 + stM3 * p7 + stM5,
    stHalfTol,
  )
  if (capped && stWarn)
    stWarn('tolerance-capped', 'Cubic conversion reached the 64-piece tolerance cap', stSource)
}

const sharedVisitor: PathSegmentVisitor = {
  move(segX, segY) {
    stTarget!.move(stM0 * segX + stM2 * segY + stM4, stM1 * segX + stM3 * segY + stM5)
    stX = stSx = segX
    stY = stSy = segY
  },
  line(segX, segY) {
    stTarget!.line(stM0 * segX + stM2 * segY + stM4, stM1 * segX + stM3 * segY + stM5)
    stX = segX
    stY = segY
  },
  quad(cx, cy, segX, segY) {
    stTarget!.quad(
      stM0 * cx + stM2 * cy + stM4,
      stM1 * cx + stM3 * cy + stM5,
      stM0 * segX + stM2 * segY + stM4,
      stM1 * segX + stM3 * segY + stM5,
    )
    stX = segX
    stY = segY
  },
  cubic(x1, y1, x2, y2, segX, segY) {
    stCubics++
    sharedPushCubic(stX, stY, x1, y1, x2, y2, segX, segY)
    stX = segX
    stY = segY
  },
  arc(rx, ry, rotation, large, sweep, segX, segY) {
    stArcs++
    if (!rx || !ry) {
      stTarget!.line(stM0 * segX + stM2 * segY + stM4, stM1 * segX + stM3 * segY + stM5)
    } else {
      if (stSigmaMax < 0) stSigmaMax = affineNorm(stMatrix)
      emitArcCubics(
        stX,
        stY,
        rx,
        ry,
        rotation,
        large,
        sweep,
        segX,
        segY,
        stSigmaMax,
        stHalfTol,
        sharedPushCubic,
      )
    }
    stX = segX
    stY = segY
  },
  close() {
    stTarget!.close()
    stX = stSx
    stY = stSy
  },
}

const sharedContours = new FlatContourBuilder()
const sharedBoundsBuilder = new ContourBoundsBuilder()
const sharedUserBoundsBuilder = new ContourBoundsBuilder()

function runStreamLocal(
  d: string,
  matrix: WindfoilAffine,
  tolerance: number,
  target: ContourTarget,
  warn: Warn | null,
  source: string,
): { cubics: number; arcs: number; error: number | undefined } {
  const m0 = matrix[0],
    m1 = matrix[1],
    m2 = matrix[2],
    m3 = matrix[3],
    m4 = matrix[4],
    m5 = matrix[5],
    halfTol = tolerance * 0.5
  let x = 0,
    y = 0,
    sx = 0,
    sy = 0,
    cubics = 0,
    arcs = 0,
    sigmaMax = -1
  const pushCubic = (
    p0: number,
    p1: number,
    p2: number,
    p3: number,
    p4: number,
    p5: number,
    p6: number,
    p7: number,
  ): void => {
    const capped = target.cubic(
      m0 * p0 + m2 * p1 + m4,
      m1 * p0 + m3 * p1 + m5,
      m0 * p2 + m2 * p3 + m4,
      m1 * p2 + m3 * p3 + m5,
      m0 * p4 + m2 * p5 + m4,
      m1 * p4 + m3 * p5 + m5,
      m0 * p6 + m2 * p7 + m4,
      m1 * p6 + m3 * p7 + m5,
      halfTol,
    )
    if (capped && warn)
      warn('tolerance-capped', 'Cubic conversion reached the 64-piece tolerance cap', source)
  }
  const error = streamPathData(d, {
    move(segX, segY) {
      target.move(m0 * segX + m2 * segY + m4, m1 * segX + m3 * segY + m5)
      x = sx = segX
      y = sy = segY
    },
    line(segX, segY) {
      target.line(m0 * segX + m2 * segY + m4, m1 * segX + m3 * segY + m5)
      x = segX
      y = segY
    },
    quad(cx, cy, segX, segY) {
      target.quad(
        m0 * cx + m2 * cy + m4,
        m1 * cx + m3 * cy + m5,
        m0 * segX + m2 * segY + m4,
        m1 * segX + m3 * segY + m5,
      )
      x = segX
      y = segY
    },
    cubic(x1, y1, x2, y2, segX, segY) {
      cubics++
      pushCubic(x, y, x1, y1, x2, y2, segX, segY)
      x = segX
      y = segY
    },
    arc(rx, ry, rotation, large, sweep, segX, segY) {
      arcs++
      if (!rx || !ry) {
        target.line(m0 * segX + m2 * segY + m4, m1 * segX + m3 * segY + m5)
      } else {
        if (sigmaMax < 0) sigmaMax = affineNorm(matrix)
        emitArcCubics(
          x,
          y,
          rx,
          ry,
          rotation,
          large,
          sweep,
          segX,
          segY,
          sigmaMax,
          halfTol,
          pushCubic,
        )
      }
      x = segX
      y = segY
    },
    close() {
      target.close()
      x = sx
      y = sy
    },
  })
  target.close()
  return { cubics, arcs, error }
}

function streamTransformedPath(
  d: string,
  matrix: WindfoilAffine,
  tolerance: number,
  target: ContourTarget,
  warn: Warn | null,
  source: string,
): boolean {
  if (stActive) {
    const res = runStreamLocal(d, matrix, tolerance, target, warn, source)
    stCubics = res.cubics
    stArcs = res.arcs
    stError = res.error
    return false
  }
  stActive = true
  try {
    stM0 = matrix[0]
    stM1 = matrix[1]
    stM2 = matrix[2]
    stM3 = matrix[3]
    stM4 = matrix[4]
    stM5 = matrix[5]
    stHalfTol = tolerance * 0.5
    stX = 0
    stY = 0
    stSx = 0
    stSy = 0
    stCubics = 0
    stArcs = 0
    stSigmaMax = -1
    stMatrix = matrix
    stTarget = target
    stWarn = warn
    stSource = source
    stError = streamPathData(d, sharedVisitor)
    target.close()
  } finally {
    stTarget = null
    stWarn = null
    stActive = false
  }
  return true
}

function buildCanonicalFloat32(
  srcData: Float32Array,
  starts: Int32Array,
  ends: Int32Array,
  contourCount: number,
  keep: Int8Array,
  outContourCount: number,
  outQuadCount: number,
): Float32Array {
  if (outContourCount === 1 && contourCount === 1 && keep[0]! > 0) {
    return srcData.slice(starts[0]! * 6, ends[0]! * 6)
  }
  const flat = new Float32Array(outQuadCount * 6)
  let writeOff = 0
  for (let i = 0; i < contourCount; i++) {
    const k = keep[i]!
    if (!k) continue
    const sOff = starts[i]! * 6,
      eOff = ends[i]! * 6
    if (k > 0) {
      flat.set(srcData.subarray(sOff, eOff), writeOff)
      writeOff += eOff - sOff
    } else {
      for (let rOff = eOff - 6; rOff >= sOff; rOff -= 6) {
        flat[writeOff] = srcData[rOff + 4]!
        flat[writeOff + 1] = srcData[rOff + 5]!
        flat[writeOff + 2] = srcData[rOff + 2]!
        flat[writeOff + 3] = srcData[rOff + 3]!
        flat[writeOff + 4] = srcData[rOff]!
        flat[writeOff + 5] = srcData[rOff + 1]!
        writeOff += 6
      }
    }
  }
  return flat
}

const emptyBounds: WindfoilBoundingBox = [0, 0, 0, 0]

/** Convert filled SVG geometry to closed, float32-exact, Y-up Windfoil outlines. */
export function convertSvgPaths(
  paths: readonly InputPathRecord[],
  options: SvgToWindfoilOptions = {},
  paintResolver?: (
    record: PathRecord,
    mapping: WindfoilAffine,
    bounds: WindfoilBoundingBox,
  ) => WindfoilSvgPaint,
): WindfoilSvgResult {
  const warnings: WindfoilSvgWarning[] = []
  const warn: Warn = (code, message, where) => {
    const warning: WindfoilSvgWarning = { code, message, ...(where ? { source: where } : {}) }
    warnings.push(warning)
    options.onWarning?.(warning)
    if ((code === 'stroke-ignored' ? options.strokes : options.unsupported) === 'error')
      throw new TypeError(`SVG ${code}: ${message}`)
  }
  const em = options.em ?? { unitsPerEm: 1000, ascent: 1000, descent: 0 },
    tolerance = options.tolerance ?? em.unitsPerEm / 4000
  if (
    !Number.isFinite(em.unitsPerEm) ||
    !Number.isFinite(em.ascent) ||
    !Number.isFinite(em.descent) ||
    !Number.isFinite(tolerance) ||
    (em.advance !== undefined && !Number.isFinite(em.advance)) ||
    em.unitsPerEm <= 0 ||
    em.ascent <= em.descent ||
    tolerance <= 0 ||
    (em.advance !== undefined && em.advance <= 0)
  )
    throw new RangeError('SVG em dimensions and tolerance must be finite and positive')
  if (
    (options.maxElements !== undefined &&
      (!Number.isSafeInteger(options.maxElements) || options.maxElements < 1)) ||
    (options.maxPathData !== undefined &&
      (!Number.isSafeInteger(options.maxPathData) || options.maxPathData < 1))
  )
    throw new RangeError('SVG limits must be positive safe integers')
  const maxElements = options.maxElements ?? 10000
  const maxPathData = options.maxPathData ?? 1000000
  let characters = 0
  const parsed: InputPathRecord[] = []
  const parsedSources: string[] = []
  for (let i = 0; i < paths.length; i++) {
    const record = paths[i]!
    const source = record.source ?? `path[${i}]`
    if (parsed.length >= maxElements || (characters += record.d.length) > maxPathData) {
      warn('limit-exceeded', 'SVG path expansion limit exceeded', source)
      break
    }
    if (record.fill === 'none' || record.alpha === 0) continue
    const t = record.transform
    if (t) {
      if (
        (t as readonly number[]).length !== 6 ||
        !Number.isFinite(t[0]) ||
        !Number.isFinite(t[1]) ||
        !Number.isFinite(t[2]) ||
        !Number.isFinite(t[3]) ||
        !Number.isFinite(t[4]) ||
        !Number.isFinite(t[5])
      )
        throw new TypeError('SVG transforms require six finite values')
      if (t[0] * t[3] - t[1] * t[2] === 0) {
        warn('degenerate-transform', 'Singular SVG transform', source)
        continue
      }
    }
    parsed.push(record)
    parsedSources.push(source)
  }
  let viewBox = options.viewBox
  let warnedErrorsInPass1 = false
  if (!viewBox) {
    warnedErrorsInPass1 = true
    const boundsBuilder = stActive ? new ContourBoundsBuilder() : sharedBoundsBuilder
    boundsBuilder.reset()
    for (let i = 0; i < parsed.length; i++) {
      const record = parsed[i]!
      streamTransformedPath(
        record.d,
        record.transform ?? identity,
        tolerance,
        boundsBuilder,
        null,
        parsedSources[i]!,
      )
      if (stError !== undefined) {
        warn('path-data-error', `Invalid path data at character ${stError}`, parsedSources[i])
      }
    }
    const bounds = boundsBuilder.bounds()
    viewBox = [bounds[0], bounds[1], bounds[2] - bounds[0] || 1, bounds[3] - bounds[1] || 1]
  }
  if (
    (viewBox as readonly number[]).length !== 4 ||
    !Number.isFinite(viewBox[0]) ||
    !Number.isFinite(viewBox[1]) ||
    !Number.isFinite(viewBox[2]) ||
    !Number.isFinite(viewBox[3]) ||
    viewBox[2] <= 0 ||
    viewBox[3] <= 0
  )
    throw new RangeError('SVG viewBox must have positive finite width and height')
  const advance = em.advance ?? (viewBox[2] * (em.ascent - em.descent)) / viewBox[3]
  const mapping = multiply(
    [1, 0, 0, -1, 0, em.ascent],
    viewportTransform(
      viewBox,
      advance,
      em.ascent - em.descent,
      options.preserveAspectRatio ?? 'xMidYMid meet',
    ),
  )
  const invMapping = invert(mapping)!
  const layers: WindfoilSvgLayer[] = []
  let contours = 0,
    cubics = 0,
    arcs = 0,
    droppedContours = 0,
    totalQuads = 0,
    monotonePieces = 0,
    mergedMinX = Infinity,
    mergedMinY = Infinity,
    mergedMaxX = -Infinity,
    mergedMaxY = -Infinity
  const checkOverlaps = options.checkOverlaps !== false
  const contourBuilder = stActive ? new FlatContourBuilder() : sharedContours
  const userBoundsBuilder = stActive ? new ContourBoundsBuilder() : sharedUserBoundsBuilder
  for (let i = 0; i < parsed.length; i++) {
    const record = parsed[i]!,
      source = parsedSources[i]!
    const transform = record.transform ? multiply(mapping, record.transform) : mapping
    contourBuilder.reset()
    streamTransformedPath(record.d, transform, tolerance, contourBuilder, warn, source)
    const pathCubics = stCubics,
      pathArcs = stArcs
    if (!warnedErrorsInPass1 && stError !== undefined) {
      warn('path-data-error', `Invalid path data at character ${stError}`, source)
    }
    const canonical = canonicalizeFlatContours(
      contourBuilder.data,
      contourBuilder.starts,
      contourBuilder.ends,
      contourBuilder.contourCount,
      record.fillRule ?? 'nonzero',
      tolerance,
      checkOverlaps,
    )
    if (canonical.intersects)
      warn(
        record.fillRule === 'evenodd' ? 'evenodd-ambiguous' : 'self-intersection',
        'Intersecting contours use nonzero winding; normalize with picosvg for exact fill',
        source,
      )
    if (!canonical.outQuadCount) continue
    const flat = buildCanonicalFloat32(
      contourBuilder.data,
      contourBuilder.starts,
      contourBuilder.ends,
      contourBuilder.contourCount,
      canonical.keep,
      canonical.outContourCount,
      canonical.outQuadCount,
    )
    const { bbox: rBox, monotone } = flatBoundsAndMonotone(flat, canonical.outQuadCount)
    const result: WindfoilGlyphOutline = {
      unitsPerEm: em.unitsPerEm,
      ascent: em.ascent,
      descent: em.descent,
      bbox: rBox,
      quadratics: flat,
    }
    const fill = record.fill ?? ''
    const needsUserBounds =
      paintResolver !== undefined &&
      record.element !== undefined &&
      (fill.charCodeAt(0) | 32) === 117 &&
      /^url\(/i.test(fill)
    let userBounds = emptyBounds
    if (needsUserBounds) {
      userBoundsBuilder.reset()
      streamTransformedPath(record.d, identity, tolerance, userBoundsBuilder, null, source)
      userBounds = userBoundsBuilder.bounds()
    }
    const paint = paintResolver
      ? paintResolver(
          record.source ? (record as PathRecord) : { ...record, source },
          transform,
          userBounds,
        )
      : colorPaint(record.fill ?? 'black', record.alpha ?? 1)
    if (paint.type === 'unsupported')
      warn('unsupported-paint', `Unsupported SVG paint ${paint.value}`, source)
    if (
      checkOverlaps &&
      layers.length > 0 &&
      rBox[0] < mergedMaxX &&
      mergedMinX < rBox[2] &&
      rBox[1] < mergedMaxY &&
      mergedMinY < rBox[3]
    ) {
      for (const layer of layers) {
        const a = layer.outline.bbox
        if (a[0] < rBox[2] && rBox[0] < a[2] && a[1] < rBox[3] && rBox[1] < a[3]) {
          warn(
            'overlap',
            'Merged SVG elements overlap; use separate layers for independent coverage',
            source,
          )
          break
        }
      }
    }
    let overflow = rBox[0] < 0 || rBox[1] < em.descent || rBox[2] > advance || rBox[3] > em.ascent
    if (!overflow && record.viewports) {
      for (const viewport of record.viewports) {
        const toViewport = multiply(viewport.inverse, invMapping),
          bounds = transformedFlatBounds(flat, canonical.outQuadCount, toViewport),
          epsilon = Math.max(viewport.width, viewport.height) * 1e-6
        if (
          bounds[0] < -epsilon ||
          bounds[1] < -epsilon ||
          bounds[2] > viewport.width + epsilon ||
          bounds[3] > viewport.height + epsilon
        ) {
          overflow = true
          break
        }
      }
    }
    if (overflow)
      warn(
        'viewport-overflow',
        'SVG ink extends outside its viewport; clipping is not applied',
        source,
      )
    layers.push({ outline: result, paint, source })
    if (rBox[0] < mergedMinX) mergedMinX = rBox[0]
    if (rBox[1] < mergedMinY) mergedMinY = rBox[1]
    if (rBox[2] > mergedMaxX) mergedMaxX = rBox[2]
    if (rBox[3] > mergedMaxY) mergedMaxY = rBox[3]
    totalQuads += canonical.outQuadCount
    monotonePieces += monotone
    contours += canonical.outContourCount
    cubics += pathCubics
    arcs += pathArcs
    droppedContours += canonical.dropped
  }
  if (monotonePieces > 640)
    warn(
      'dense-outline',
      'Outline exceeds 640 monotone pieces; split independent parts into separate keys',
    )
  if (!totalQuads) warn('empty', 'SVG contains no filled geometry')
  let mergedFlat: Float32Array
  if (layers.length === 1) {
    mergedFlat = new Float32Array(layers[0]!.outline.quadratics)
  } else {
    mergedFlat = new Float32Array(totalQuads * 6)
    let writeOffset = 0
    for (const layer of layers) {
      const layerQuads = layer.outline.quadratics as Float32Array
      mergedFlat.set(layerQuads, writeOffset)
      writeOffset += layerQuads.length
    }
  }
  const mergedOutline: WindfoilGlyphOutline = {
    unitsPerEm: em.unitsPerEm,
    ascent: em.ascent,
    descent: em.descent,
    bbox: totalQuads ? [mergedMinX, mergedMinY, mergedMaxX, mergedMaxY] : [0, 0, 0, 0],
    quadratics: mergedFlat,
  }
  return {
    outline: mergedOutline,
    layers,
    warnings,
    viewBox,
    advance,
    stats: { contours, quadratics: totalQuads, monotonePieces, cubics, arcs, droppedContours },
  }
}

/** DOM-free SVG path conversion, suitable for Node scripts and workers. */
export function windfoilOutlineFromSvgPaths(
  source: WindfoilSvgPath | readonly WindfoilSvgPath[],
  options: SvgToWindfoilOptions = {},
): WindfoilSvgResult {
  const paths: readonly WindfoilSvgPath[] = Array.isArray(source)
    ? (source as readonly WindfoilSvgPath[])
    : [source as WindfoilSvgPath]
  return convertSvgPaths(paths, options)
}
