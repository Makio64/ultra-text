import type { WindfoilShapePathLike } from '../../types.js'
import { readViewBox, type PathRecord, type Warn } from './document.js'
interface Vector {
  x: number
  y: number
}
interface Curve {
  isLineCurve?: boolean
  isQuadraticBezierCurve?: boolean
  isCubicBezierCurve?: boolean
  isEllipseCurve?: boolean
  v0?: Vector
  v1?: Vector
  v2?: Vector
  v3?: Vector
  aX?: number
  aY?: number
  xRadius?: number
  yRadius?: number
  aStartAngle?: number
  aEndAngle?: number
  aClockwise?: boolean
  aRotation?: number
}
export function shapePaths(
  source: { readonly paths: readonly WindfoilShapePathLike[]; readonly xml?: Element | Document },
  warn: Warn,
): { paths: PathRecord[]; viewBox?: readonly [number, number, number, number]; aspect: string } {
  const root =
      source.xml && ('documentElement' in source.xml ? source.xml.documentElement : source.xml),
    viewBox = root ? readViewBox(root) : undefined
  if (root?.querySelector('svg'))
    warn('nested-viewport-lost', 'SVGLoader does not preserve nested SVG viewports')
  const paths = source.paths.map((path, index): PathRecord => {
    let d = ''
    for (const sub of path.subPaths) {
      const curves = sub.curves
      let first = true
      for (const object of curves) {
        const curve = object as Curve
        if (curve.isLineCurve && curve.v1 && curve.v2) {
          if (first) d += `M${curve.v1.x} ${curve.v1.y}`
          d += `L${curve.v2.x} ${curve.v2.y}`
        } else if (curve.isQuadraticBezierCurve && curve.v0 && curve.v1 && curve.v2) {
          if (first) d += `M${curve.v0.x} ${curve.v0.y}`
          d += `Q${curve.v1.x} ${curve.v1.y} ${curve.v2.x} ${curve.v2.y}`
        } else if (curve.isCubicBezierCurve && curve.v0 && curve.v1 && curve.v2 && curve.v3) {
          if (first) d += `M${curve.v0.x} ${curve.v0.y}`
          d += `C${curve.v1.x} ${curve.v1.y} ${curve.v2.x} ${curve.v2.y} ${curve.v3.x} ${curve.v3.y}`
        } else if (curve.isEllipseCurve) {
          const {
            aX = 0,
            aY = 0,
            xRadius = 1,
            yRadius = 1,
            aStartAngle = 0,
            aEndAngle = 2 * Math.PI,
            aClockwise = false,
            aRotation = 0,
          } = curve
          let delta = aEndAngle - aStartAngle
          while (delta < 0) delta += Math.PI * 2
          while (delta > Math.PI * 2) delta -= Math.PI * 2
          if (aClockwise) delta = delta === Math.PI * 2 ? -Math.PI * 2 : delta - Math.PI * 2
          const cosR = Math.cos(aRotation),
            sinR = Math.sin(aRotation)
          if (first) {
            const c0 = Math.cos(aStartAngle),
              s0 = Math.sin(aStartAngle)
            d += `M${aX + xRadius * c0 * cosR - yRadius * s0 * sinR} ${aY + xRadius * c0 * sinR + yRadius * s0 * cosR}`
          }
          const count = Math.max(1, Math.ceil(Math.abs(delta) / (Math.PI / 2))),
            rotDeg = (aRotation * 180) / Math.PI,
            sweepFlag = aClockwise ? 0 : 1
          for (let i = 1; i <= count; i++) {
            const a = aStartAngle + (delta * i) / count,
              ca = Math.cos(a),
              sa = Math.sin(a)
            d += `A${xRadius} ${yRadius} ${rotDeg} 0 ${sweepFlag} ${aX + xRadius * ca * cosR - yRadius * sa * sinR} ${aY + xRadius * ca * sinR + yRadius * sa * cosR}`
          }
        } else warn('unsupported-element', 'Unsupported SVGLoader curve', `path[${index}]`)
        first = false
      }
      d += 'Z'
    }
    const raw = path.userData?.['style'],
      style = typeof raw === 'object' && raw !== null ? (raw as Record<string, unknown>) : null
    if (style?.['stroke'] && style['stroke'] !== 'none' && Number(style['strokeWidth'] ?? 1) > 0)
      warn('stroke-ignored', 'SVGLoader strokes are ignored', `path[${index}]`)
    return {
      d,
      source: `path[${index}]`,
      fill: typeof style?.['fill'] === 'string' ? style['fill'] : 'black',
      fillRule: style?.['fillRule'] === 'evenodd' ? 'evenodd' : 'nonzero',
      alpha: style ? Number(style['opacity'] ?? 1) * Number(style['fillOpacity'] ?? 1) : 1,
    }
  })
  return {
    paths,
    ...(viewBox ? { viewBox } : {}),
    aspect: root?.getAttribute('preserveAspectRatio') ?? 'xMidYMid meet',
  }
}
