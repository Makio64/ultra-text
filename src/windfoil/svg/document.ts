/* SVG CSSOM uses an empty string for missing values, which must fall through. */
/* eslint-disable @typescript-eslint/prefer-nullish-coalescing */
import type {
  SvgToWindfoilOptions,
  WindfoilAffine,
  WindfoilSvgPath,
  WindfoilSvgWarningCode,
} from '../../types.js'
import { identity, invert, multiply } from './curves.js'
import { viewportTransform } from './viewport.js'
export type Warn = (code: WindfoilSvgWarningCode, message: string, source?: string) => void
export interface SvgViewport {
  readonly inverse: WindfoilAffine
  readonly width: number
  readonly height: number
}
export interface PathRecord extends WindfoilSvgPath {
  readonly source: string
  readonly alpha?: number
  readonly element?: Element
  readonly viewport?: readonly [number, number]
  readonly viewports?: readonly SvgViewport[]
}

const transformCache = new Map<string, WindfoilAffine>()
const transformNums = new Float64Array(6)

function isWs(c: number): boolean {
  return c === 32 || (c >= 9 && c <= 13)
}

export function parseTransform(text: string): WindfoilAffine {
  if (!text) return identity
  const cached = transformCache.get(text)
  if (cached) return cached
  const len = text.length
  let i = 0
  let lastClose = 0
  let r0 = 1,
    r1 = 0,
    r2 = 0,
    r3 = 1,
    r4 = 0,
    r5 = 0
  while (i < len) {
    while (i < len && (isWs(text.charCodeAt(i)) || text.charCodeAt(i) === 44)) i++
    if (i >= len) break
    const nameStart = i
    while (i < len) {
      const c = text.charCodeAt(i)
      if ((c >= 65 && c <= 90) || (c >= 97 && c <= 122)) i++
      else break
    }
    if (i === nameStart) throw new TypeError('Invalid SVG transform')
    const name = text.slice(nameStart, i)
    while (i < len && isWs(text.charCodeAt(i))) i++
    if (text.charCodeAt(i) !== 40) throw new TypeError('Invalid SVG transform')
    i++
    const closeIdx = text.indexOf(')', i)
    if (closeIdx < 0) throw new TypeError('Invalid SVG transform')
    let nCount = 0
    let p = i
    while (p < closeIdx) {
      while (p < closeIdx) {
        const c = text.charCodeAt(p)
        if (isWs(c) || c === 44) p++
        else break
      }
      if (p >= closeIdx) break
      const tokStart = p
      while (p < closeIdx) {
        const c = text.charCodeAt(p)
        if (isWs(c) || c === 44) break
        p++
      }
      const val = Number(text.slice(tokStart, p))
      if (!Number.isFinite(val)) throw new TypeError('Invalid SVG transform parameters')
      if (nCount >= 6) throw new TypeError(`Unsupported SVG transform ${name}`)
      transformNums[nCount++] = val
    }
    const a = transformNums[0]!,
      b = nCount > 1 ? transformNums[1]! : 0,
      c = nCount > 2 ? transformNums[2]! : 0
    let m0 = 1,
      m1 = 0,
      m2 = 0,
      m3 = 1,
      m4 = 0,
      m5 = 0
    if (name === 'matrix' && nCount === 6) {
      m0 = a
      m1 = b
      m2 = c
      m3 = transformNums[3]!
      m4 = transformNums[4]!
      m5 = transformNums[5]!
    } else if (name === 'translate' && nCount >= 1 && nCount <= 2) {
      m4 = a
      m5 = b
    } else if (name === 'scale' && nCount >= 1 && nCount <= 2) {
      m0 = a
      m3 = nCount === 2 ? b : a
    } else if (name === 'rotate' && (nCount === 1 || nCount === 3)) {
      const angle = (a * Math.PI) / 180,
        co = Math.cos(angle),
        si = Math.sin(angle)
      m0 = co
      m1 = si
      m2 = -si
      m3 = co
      m4 = b - co * b + si * c
      m5 = c - si * b - co * c
    } else if (name === 'skewX' && nCount === 1) {
      m2 = Math.tan((a * Math.PI) / 180)
    } else if (name === 'skewY' && nCount === 1) {
      m1 = Math.tan((a * Math.PI) / 180)
    } else throw new TypeError(`Unsupported SVG transform ${name}`)
    const nr0 = r0 * m0 + r2 * m1,
      nr1 = r1 * m0 + r3 * m1,
      nr2 = r0 * m2 + r2 * m3,
      nr3 = r1 * m2 + r3 * m3,
      nr4 = r0 * m4 + r2 * m5 + r4,
      nr5 = r1 * m4 + r3 * m5 + r5
    r0 = nr0
    r1 = nr1
    r2 = nr2
    r3 = nr3
    r4 = nr4
    r5 = nr5
    i = lastClose = closeIdx + 1
  }
  if (lastClose < len) {
    while (lastClose < len && isWs(text.charCodeAt(lastClose))) lastClose++
    if (lastClose < len) throw new TypeError('Invalid SVG transform')
  }
  const out: WindfoilAffine = [r0, r1, r2, r3, r4, r5]
  if (transformCache.size >= 512) transformCache.clear()
  transformCache.set(text, out)
  return out
}

function parseViewBoxToken(value: string, start: number, end: number): number {
  let i = start
  let neg = false
  let ch = value.charCodeAt(i)
  if (ch === 43 || ch === 45) {
    neg = ch === 45
    i++
  }
  let val = 0,
    digits = 0
  while (i < end) {
    ch = value.charCodeAt(i)
    if (ch >= 48 && ch <= 57) {
      val = val * 10 + (ch - 48)
      digits++
      i++
    } else break
  }
  if (i === end && digits > 0 && digits <= 15) return neg ? (val === 0 ? 0 : -val) : val
  const parsed = Number(value.slice(start, end))
  if (!Number.isFinite(parsed)) throw new TypeError('Invalid SVG viewBox')
  return parsed
}

function parseDimensionAttr(raw: string | null): number {
  if (!raw) return 0
  if (raw.endsWith('px')) return Number(raw.slice(0, -2))
  return Number(raw)
}

export function readViewBox(root: Element): readonly [number, number, number, number] | undefined {
  const value = root.getAttribute('viewBox')
  if (value) {
    let lo = 0,
      hi = value.length
    while (lo < hi && isWs(value.charCodeAt(lo))) lo++
    while (hi > lo && isWs(value.charCodeAt(hi - 1))) hi--
    if (lo >= hi || value.charCodeAt(lo) === 44 || value.charCodeAt(hi - 1) === 44)
      throw new TypeError('Invalid SVG viewBox')
    let i = lo
    const readOne = (): number => {
      const start = i
      while (i < hi) {
        const c = value.charCodeAt(i)
        if (isWs(c) || c === 44) break
        i++
      }
      if (i === start) throw new TypeError('Invalid SVG viewBox')
      return parseViewBoxToken(value, start, i)
    }
    const skipSep = (): void => {
      const sepStart = i
      while (i < hi) {
        const c = value.charCodeAt(i)
        if (isWs(c) || c === 44) i++
        else break
      }
      if (i === sepStart || i >= hi) throw new TypeError('Invalid SVG viewBox')
    }
    const v0 = readOne()
    skipSep()
    const v1 = readOne()
    skipSep()
    const v2 = readOne()
    skipSep()
    const v3 = readOne()
    if (i !== hi) throw new TypeError('Invalid SVG viewBox')
    return [v0, v1, v2, v3]
  }
  const width = parseDimensionAttr(root.getAttribute('width')),
    height = parseDimensionAttr(root.getAttribute('height'))
  return width && height ? [0, 0, width, height] : undefined
}
export { viewportTransform } from './viewport.js'

interface InheritedStyle {
  fill: string
  'fill-rule': string
  'fill-opacity': string
  visibility: string
  stroke: string
  'stroke-width': string
  color: string
}
const EMPTY_STYLE: InheritedStyle = {
  fill: '',
  'fill-rule': '',
  'fill-opacity': '',
  visibility: '',
  stroke: '',
  'stroke-width': '',
  color: '',
}
const allStyleKeys = [
  'fill',
  'fill-rule',
  'fill-opacity',
  'visibility',
  'stroke',
  'stroke-width',
  'color',
  'display',
  'opacity',
  'clip-path',
  'mask',
  'filter',
] as const
const CONTAINER_TAGS = new Set(['svg', 'g', 'a', 'switch', 'symbol'])
const SKIPPED_TAGS = new Set([
  'defs',
  'clipPath',
  'mask',
  'linearGradient',
  'radialGradient',
  'pattern',
  'marker',
  'title',
  'desc',
  'metadata',
])

function trimRange(s: string, start: number, end: number): string {
  while (start < end && isWs(s.charCodeAt(start))) start++
  while (end > start && isWs(s.charCodeAt(end - 1))) end--
  return start === 0 && end === s.length ? s : s.slice(start, end)
}

export function inlineValue(element: Element, name: string): string | undefined {
  const rawStyle = element.getAttribute('style')
  if (rawStyle) {
    let end = rawStyle.length
    while (end > 0) {
      const semi = rawStyle.lastIndexOf(';', end - 1)
      const start = semi + 1
      const colon = rawStyle.indexOf(':', start)
      if (colon >= 0 && colon < end && trimRange(rawStyle, start, colon) === name) {
        return trimRange(rawStyle, colon + 1, end)
      }
      end = semi
    }
  }
  return element.getAttribute(name) ?? undefined
}

function parseSvgLength(value: string | null | undefined, base: number, fallback = 0): number {
  if (value == null || value === '') return fallback
  if (value === 'auto') return NaN
  let start = 0,
    end = value.length
  while (start < end && isWs(value.charCodeAt(start))) start++
  while (end > start && isWs(value.charCodeAt(end - 1))) end--
  if (start >= end) throw new TypeError(`Unsupported SVG length ${value}`)
  let isPercent = false
  if (value.charCodeAt(end - 1) === 37) {
    isPercent = true
    end--
  } else if (
    end - start >= 3 &&
    (value.charCodeAt(end - 2) | 32) === 112 &&
    (value.charCodeAt(end - 1) | 32) === 120
  ) {
    end -= 2
  }
  let i = start
  let ch = value.charCodeAt(i)
  let neg = false
  if (ch === 43 || ch === 45) {
    neg = ch === 45
    i++
  }
  let intVal = 0,
    intDigits = 0
  while (i < end) {
    ch = value.charCodeAt(i)
    if (ch >= 48 && ch <= 57) {
      intVal = intVal * 10 + (ch - 48)
      intDigits++
      i++
    } else break
  }
  let fracDigits = 0
  if (i < end && value.charCodeAt(i) === 46) {
    i++
    while (i < end) {
      ch = value.charCodeAt(i)
      if (ch >= 48 && ch <= 57) {
        fracDigits++
        i++
      } else break
    }
    if (!fracDigits) throw new TypeError(`Unsupported SVG length ${value}`)
  } else if (!intDigits) {
    throw new TypeError(`Unsupported SVG length ${value}`)
  }
  let hasExp = false
  if (i < end) {
    ch = value.charCodeAt(i)
    if (ch === 101 || ch === 69) {
      hasExp = true
      i++
      if (i < end && (value.charCodeAt(i) === 43 || value.charCodeAt(i) === 45)) i++
      let expDigits = 0
      while (i < end) {
        ch = value.charCodeAt(i)
        if (ch >= 48 && ch <= 57) {
          expDigits++
          i++
        } else break
      }
      if (!expDigits) throw new TypeError(`Unsupported SVG length ${value}`)
    }
  }
  if (i !== end) throw new TypeError(`Unsupported SVG length ${value}`)
  const num =
    !hasExp && fracDigits === 0 && intDigits <= 15
      ? neg
        ? intVal === 0
          ? 0
          : -intVal
        : intVal
      : parseFloat(value.slice(start, end))
  return isPercent ? (num * base) / 100 : num
}

function collectIds(node: Element, map: Map<string, Element>): void {
  const id = node.id
  if (id && !map.has(id)) map.set(id, node)
  for (const child of node.children) collectIds(child, map)
}

export function walkSvg(
  root: Element,
  options: SvgToWindfoilOptions,
  warn: Warn,
): { paths: PathRecord[]; viewBox?: readonly [number, number, number, number]; aspect: string } {
  const paths: PathRecord[] = [],
    viewBox = readViewBox(root),
    aspect =
      options.preserveAspectRatio ?? root.getAttribute('preserveAspectRatio') ?? 'xMidYMid meet'
  const screen = root as SVGGraphicsElement,
    live =
      options.computedStyle !== false &&
      root.isConnected &&
      typeof screen.getScreenCTM === 'function' &&
      typeof getComputedStyle === 'function'
  const fromMatrix = (m: DOMMatrix): WindfoilAffine => [m.a, m.b, m.c, m.d, m.e, m.f]
  const rootMatrix = live ? screen.getScreenCTM() : null,
    rootInverse = rootMatrix ? invert(fromMatrix(rootMatrix)) : null
  let count = 0,
    characters = 0,
    stopped = false,
    index = 0
  let idMap: Map<string, Element> | null = null
  const resolveById = (id: string): Element | null => {
    if (!idMap) {
      idMap = new Map<string, Element>()
      collectIds(root, idMap)
    }
    return idMap.get(id) ?? null
  }
  const stack: Element[] = []
  const visit = (
    element: Element,
    parentMatrix: WindfoilAffine,
    parentStyle: InheritedStyle,
    opacity: number,
    viewport: readonly [number, number],
    referenced = false,
    viewports: readonly SvgViewport[] = [],
    useTarget = false,
  ): void => {
    if (stopped) return
    const tag = element.localName
    if (tag === 'symbol' && !useTarget) {
      index++
      return
    }
    let fill = parentStyle.fill,
      fillRule = parentStyle['fill-rule'],
      fillOpacity = parentStyle['fill-opacity'],
      visibility = parentStyle.visibility,
      stroke = parentStyle.stroke,
      strokeWidth = parentStyle['stroke-width'],
      color = parentStyle.color,
      display = '',
      ownOpacity = '',
      clipPath = '',
      mask = '',
      filter = '',
      inheritedDirty = false,
      rawStyle = '',
      rawTransform: string | null = null,
      rawD: string | null = null,
      elemId = ''
    const computed = live && !referenced ? getComputedStyle(element) : null
    if (computed) {
      elemId = element.id
      rawTransform = element.getAttribute('transform')
      if (tag === 'path') rawD = element.getAttribute('d')
      const resolved: Record<string, string> = {}
      for (const key of allStyleKeys) {
        resolved[key] =
          computed.getPropertyValue(key) ||
          inlineValue(element, key) ||
          (key in parentStyle ? parentStyle[key as keyof InheritedStyle] : '') ||
          ''
      }
      fill = resolved['fill']!
      fillRule = resolved['fill-rule']!
      fillOpacity = resolved['fill-opacity']!
      visibility = resolved['visibility']!
      stroke = resolved['stroke']!
      strokeWidth = resolved['stroke-width']!
      color = resolved['color']!
      display = resolved['display']!
      ownOpacity = resolved['opacity']!
      clipPath = resolved['clip-path']!
      mask = resolved['mask']!
      filter = resolved['filter']!
      inheritedDirty = true
    } else {
      const attrs = element.attributes
      for (let ai = 0, al = attrs.length; ai < al; ai++) {
        const attr = attrs[ai]!,
          name = attr.name,
          val = attr.value
        if (name === 'd') rawD = val
        else if (name === 'transform') rawTransform = val
        else if (name === 'id') elemId = val
        else if (name === 'style') rawStyle = val
        else if (val) {
          switch (name) {
            case 'fill':
              fill = val
              inheritedDirty = true
              break
            case 'fill-rule':
              fillRule = val
              inheritedDirty = true
              break
            case 'fill-opacity':
              fillOpacity = val
              inheritedDirty = true
              break
            case 'visibility':
              visibility = val
              inheritedDirty = true
              break
            case 'stroke':
              stroke = val
              inheritedDirty = true
              break
            case 'stroke-width':
              strokeWidth = val
              inheritedDirty = true
              break
            case 'color':
              color = val
              inheritedDirty = true
              break
            case 'display':
              display = val
              break
            case 'opacity':
              ownOpacity = val
              break
            case 'clip-path':
              clipPath = val
              break
            case 'mask':
              mask = val
              break
            case 'filter':
              filter = val
              break
          }
        }
      }
      if (rawStyle) {
        let pos = 0
        const sLen = rawStyle.length
        while (pos < sLen) {
          let semi = rawStyle.indexOf(';', pos)
          if (semi < 0) semi = sLen
          const colon = rawStyle.indexOf(':', pos)
          if (colon >= 0 && colon < semi) {
            const k = trimRange(rawStyle, pos, colon)
            const v = trimRange(rawStyle, colon + 1, semi)
            switch (k) {
              case 'fill':
                fill = v || parentStyle.fill
                inheritedDirty = true
                break
              case 'fill-rule':
                fillRule = v || parentStyle['fill-rule']
                inheritedDirty = true
                break
              case 'fill-opacity':
                fillOpacity = v || parentStyle['fill-opacity']
                inheritedDirty = true
                break
              case 'visibility':
                visibility = v || parentStyle.visibility
                inheritedDirty = true
                break
              case 'stroke':
                stroke = v || parentStyle.stroke
                inheritedDirty = true
                break
              case 'stroke-width':
                strokeWidth = v || parentStyle['stroke-width']
                inheritedDirty = true
                break
              case 'color':
                color = v || parentStyle.color
                inheritedDirty = true
                break
              case 'display':
                display = v
                break
              case 'opacity':
                ownOpacity = v
                break
              case 'clip-path':
                clipPath = v
                break
              case 'mask':
                mask = v
                break
              case 'filter':
                filter = v
                break
            }
          }
          pos = semi + 1
        }
      }
    }
    const source = elemId ? `${tag}#${elemId}` : `${tag}[${index++}]`
    if (display === 'none') return
    const alpha = opacity * (ownOpacity === '' ? 1 : Number(ownOpacity))
    if (alpha === 0) return
    if (tag === 'style') {
      if (!live) warn('stylesheet-ignored', 'Detached SVG style sheets are ignored', source)
      return
    }
    if (clipPath && clipPath !== 'none')
      warn('clip-path-ignored', 'SVG clip-path is ignored', source)
    if (mask && mask !== 'none') warn('mask-ignored', 'SVG mask is ignored', source)
    if (filter && filter !== 'none') warn('filter-ignored', 'SVG filter is ignored', source)
    let matrix: WindfoilAffine
    if (rawTransform) {
      try {
        const parsedTransform = parseTransform(rawTransform)
        matrix =
          parentMatrix === identity ? parsedTransform : multiply(parentMatrix, parsedTransform)
      } catch {
        warn('degenerate-transform', 'Invalid SVG transform', source)
        return
      }
    } else {
      matrix = parentMatrix
    }
    if (live && !referenced && rootInverse && element !== root) {
      const ctm = (element as unknown as { getScreenCTM?: () => DOMMatrix | null }).getScreenCTM?.()
      if (ctm) matrix = multiply(rootInverse, fromMatrix(ctm))
    }
    if (matrix !== identity) {
      const det = matrix[0] * matrix[3] - matrix[1] * matrix[2]
      if (!Number.isFinite(det) || det === 0) {
        warn('degenerate-transform', 'Singular SVG transform', source)
        return
      }
    }
    let localViewport = viewport,
      localViewports = viewports
    try {
      if (tag !== 'path') {
        if ((tag === 'svg' && element !== root) || tag === 'symbol') {
          const width = parseSvgLength(element.getAttribute('width'), viewport[0], viewport[0]),
            height = parseSvgLength(element.getAttribute('height'), viewport[1], viewport[1]),
            box = readViewBox(element)
          if (width <= 0 || height <= 0) return
          const viewportMatrix = box
            ? viewportTransform(
                box,
                width,
                height,
                element.getAttribute('preserveAspectRatio') ?? 'xMidYMid meet',
              )
            : identity
          if (!live || referenced)
            matrix = multiply(
              matrix,
              multiply(
                [
                  1,
                  0,
                  0,
                  1,
                  parseSvgLength(element.getAttribute('x'), viewport[0]),
                  parseSvgLength(element.getAttribute('y'), viewport[1]),
                ],
                viewportMatrix,
              ),
            )
          localViewport = box ? [box[2], box[3]] : [width, height]
          // The clip frame precedes viewBox mapping, so meet letterboxing belongs
          // to the viewport and rotated ancestors do not enlarge its rectangle.
          localViewports = [
            ...viewports,
            { inverse: invert(multiply(matrix, invert(viewportMatrix)!))!, width, height },
          ]
        }
        if (tag === 'use') {
          const href = element.getAttribute('href') ?? element.getAttribute('xlink:href') ?? ''
          if (!href.startsWith('#')) {
            warn('external-reference', 'Only same-document SVG references are supported', source)
            return
          }
          const target = resolveById(href.slice(1))
          if (!target) {
            warn('external-reference', `Missing SVG reference ${href}`, source)
            return
          }
          if (stack.includes(target)) {
            warn('external-reference', `Cyclic SVG reference ${href}`, source)
            return
          }
          const ux = parseSvgLength(element.getAttribute('x'), viewport[0])
          const uy = parseSvgLength(element.getAttribute('y'), viewport[1])
          const useMatrix: WindfoilAffine =
            ux === 0 && uy === 0
              ? matrix
              : [
                  matrix[0],
                  matrix[1],
                  matrix[2],
                  matrix[3],
                  matrix[0] * ux + matrix[2] * uy + matrix[4],
                  matrix[1] * ux + matrix[3] * uy + matrix[5],
                ]
          const wAttr = element.getAttribute('width'),
            hAttr = element.getAttribute('height')
          const useViewport: readonly [number, number] =
            wAttr === null && hAttr === null
              ? viewport
              : [
                  parseSvgLength(wAttr, viewport[0], viewport[0]),
                  parseSvgLength(hAttr, viewport[1], viewport[1]),
                ]
          const childStyle = inheritedDirty
            ? {
                fill,
                'fill-rule': fillRule,
                'fill-opacity': fillOpacity,
                visibility,
                stroke,
                'stroke-width': strokeWidth,
                color,
              }
            : parentStyle
          stack.push(target)
          try {
            visit(target, useMatrix, childStyle, alpha, useViewport, true, viewports, true)
          } finally {
            stack.pop()
          }
          return
        }
        if (CONTAINER_TAGS.has(tag)) {
          const children = element.children,
            childLimit = tag === 'switch' ? Math.min(1, children.length) : children.length,
            firstPath = paths.length
          const childStyle = inheritedDirty
            ? {
                fill,
                'fill-rule': fillRule,
                'fill-opacity': fillOpacity,
                visibility,
                stroke,
                'stroke-width': strokeWidth,
                color,
              }
            : parentStyle
          for (let i = 0; i < childLimit; i++)
            visit(
              children[i]!,
              matrix,
              childStyle,
              alpha,
              localViewport,
              referenced,
              localViewports,
            )
          const ownOpacityNum = Number(ownOpacity)
          if (ownOpacityNum > 0 && ownOpacityNum < 1 && paths.length - firstPath > 1)
            warn(
              'unsupported-element',
              'Group opacity across multiple paints requires isolated compositing',
              source,
            )
          return
        }
        if (SKIPPED_TAGS.has(tag)) return
      }
      if (stroke && stroke !== 'none' && parseSvgLength(strokeWidth, viewport[0], 1) > 0)
        warn('stroke-ignored', 'SVG strokes must be expanded to filled paths', source)
      if (
        visibility === 'hidden' ||
        visibility === 'collapse' ||
        fill === 'none' ||
        Number(fillOpacity || 1) === 0
      )
        return
      let d = ''
      if (tag === 'path') d = rawD ?? ''
      else if (tag === 'rect') {
        const x = parseSvgLength(element.getAttribute('x'), viewport[0]),
          y = parseSvgLength(element.getAttribute('y'), viewport[1]),
          w = parseSvgLength(element.getAttribute('width'), viewport[0]),
          h = parseSvgLength(element.getAttribute('height'), viewport[1])
        if (w <= 0 || h <= 0) return
        let rx = parseSvgLength(element.getAttribute('rx'), viewport[0], NaN),
          ry = parseSvgLength(element.getAttribute('ry'), viewport[1], NaN)
        if (Number.isNaN(rx)) rx = Number.isNaN(ry) ? 0 : ry
        if (Number.isNaN(ry)) ry = rx
        rx = Math.min(w / 2, Math.max(0, rx))
        ry = Math.min(h / 2, Math.max(0, ry))
        d =
          rx && ry
            ? `M${x + rx} ${y}H${x + w - rx}A${rx} ${ry} 0 0 1 ${x + w} ${y + ry}V${y + h - ry}A${rx} ${ry} 0 0 1 ${x + w - rx} ${y + h}H${x + rx}A${rx} ${ry} 0 0 1 ${x} ${y + h - ry}V${y + ry}A${rx} ${ry} 0 0 1 ${x + rx} ${y}Z`
            : `M${x} ${y}h${w}v${h}h${-w}Z`
      } else if (tag === 'circle' || tag === 'ellipse') {
        const x = parseSvgLength(element.getAttribute('cx'), viewport[0]),
          y = parseSvgLength(element.getAttribute('cy'), viewport[1])
        let rx = parseSvgLength(
            element.getAttribute(tag === 'circle' ? 'r' : 'rx'),
            tag === 'circle' ? Math.hypot(viewport[0], viewport[1]) / Math.SQRT2 : viewport[0],
            NaN,
          ),
          ry = tag === 'circle' ? rx : parseSvgLength(element.getAttribute('ry'), viewport[1], NaN)
        if (Number.isNaN(rx)) rx = Number.isNaN(ry) ? 0 : ry
        if (Number.isNaN(ry)) ry = rx
        if (rx <= 0 || ry <= 0) return
        d = `M${x + rx} ${y}A${rx} ${ry} 0 1 1 ${x - rx} ${y}A${rx} ${ry} 0 1 1 ${x + rx} ${y}Z`
      } else if (tag === 'polygon' || tag === 'polyline')
        d = `M${element.getAttribute('points') ?? ''}Z`
      else if (tag === 'line') return
      else {
        warn('unsupported-element', `Unsupported SVG element ${tag}`, source)
        return
      }
      if (
        ++count > (options.maxElements ?? 10000) ||
        (characters += d.length) > (options.maxPathData ?? 1000000)
      ) {
        warn('limit-exceeded', 'SVG expansion limit exceeded', source)
        stopped = true
        return
      }
      paths.push({
        d,
        fillRule: fillRule === 'evenodd' ? 'evenodd' : 'nonzero',
        fill: fill || 'black',
        transform: matrix,
        alpha: alpha * Number(fillOpacity || 1),
        source,
        element,
        viewport: localViewport,
        ...(localViewports.length ? { viewports: localViewports } : {}),
      })
    } catch (error) {
      if (error instanceof TypeError && error.message.startsWith('SVG ')) throw error
      warn('unsupported-unit', error instanceof Error ? error.message : String(error), source)
    }
  }
  visit(root, identity, EMPTY_STYLE, 1, viewBox ? [viewBox[2], viewBox[3]] : [100, 100])
  return { paths, ...(viewBox ? { viewBox } : {}), aspect }
}
