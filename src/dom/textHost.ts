import type { TextClass, TextCss } from '../types.js'

const UNITLESS = new Set(
  'animation-iteration-count aspect-ratio column-count fill-opacity flex flex-grow flex-shrink font-size-adjust font-weight initial-letter line-clamp line-height math-depth opacity order orphans scale stop-opacity stroke-miterlimit stroke-opacity tab-size widows z-index zoom'.split(
    ' ',
  ),
)
const UNITLESS_RE = /^(?:border-image-|grid-(?:column|row))/

export interface TextHostOptions {
  css?: TextCss
  cssClass?: TextClass
  parent?: HTMLElement
}

export function cssDeclarations(document: Document, css: TextCss): string {
  if (typeof css === 'string') return css
  const style = document.createElement('div').style
  for (const [key, value] of Object.entries(css)) {
    if (value === null || value === undefined) continue
    const property = key.startsWith('--')
      ? key
      : key === 'cssFloat'
        ? 'float'
        : key
            .replace(/[A-Z]/g, (letter) => `-${letter.toLowerCase()}`)
            .replace(/^(webkit|moz|ms|o)-/, '-$1-')
    const unprefixed = property.replace(/^-(webkit|moz|ms|o)-/, '')
    if (typeof value === 'number' && !Number.isFinite(value))
      throw new TypeError(`Text: CSS ${key} must be finite`)
    style.setProperty(
      property,
      typeof value === 'number' &&
        !key.startsWith('--') &&
        !UNITLESS.has(unprefixed) &&
        !UNITLESS_RE.test(unprefixed)
        ? `${value}px`
        : String(value),
    )
  }
  return style.cssText
}

export function classNames(cssClass: TextClass): string {
  const names =
    typeof cssClass === 'string'
      ? cssClass
      : Array.isArray(cssClass)
        ? cssClass.join(' ')
        : Object.keys(cssClass)
            .filter((k) => (cssClass as Readonly<Record<string, boolean | undefined>>)[k])
            .join(' ')
  return [...new Set(names.trim().split(/\s+/).filter(Boolean))].join(' ')
}

export function copyTextOptions<T extends TextHostOptions>(options: T): T {
  const { css, cssClass } = options
  return {
    ...options,
    ...(typeof css === 'object' ? { css: Object.freeze({ ...css }) } : {}),
    ...(typeof cssClass === 'object'
      ? {
          cssClass: Object.freeze(
            Array.isArray(cssClass)
              ? [...(cssClass as readonly string[])]
              : { ...(cssClass as object) },
          ),
        }
      : {}),
  }
}

export function createTextSource(
  message: string,
  options: TextHostOptions,
): readonly [HTMLElement, HTMLElement, HTMLElement] {
  const parent =
    options.parent ??
    (typeof globalThis.document === 'undefined' ? undefined : globalThis.document.body)
  if (!parent?.isConnected)
    throw new Error('Text: parent must be connected; create text after document.body is available')
  const document = parent.ownerDocument
  const host = document.createElement('div')
  host.setAttribute('data-ultra-text-host', '')
  host.style.cssText =
    'position:fixed;left:0;top:0;display:grid;width:max-content;max-width:100%;min-width:1px;min-height:1px;margin:0;padding:0;border:0;clip-path:inset(100%);pointer-events:none;z-index:-2147483648;-webkit-text-size-adjust:none;-moz-text-size-adjust:none;text-size-adjust:none;'.replaceAll(
      ';',
      '!important;',
    ) + 'white-space:pre-wrap;'
  const source = document.createElement('div')
  source.setAttribute('data-sdf-block', '')
  source.textContent = message
  if (options.css !== undefined) source.style.cssText = cssDeclarations(document, options.css)
  if (options.cssClass !== undefined) source.className = classNames(options.cssClass)
  host.append(source)
  return [parent, host, source]
}

export function waitForHostFonts(
  document: Document,
  signals: readonly AbortSignal[],
): Promise<void> {
  return new Promise((resolve, reject) => {
    const cleanup = () => {
      for (const s of signals) s.removeEventListener('abort', aborted)
    }
    const aborted = () => {
      cleanup()
      // eslint-disable-next-line @typescript-eslint/prefer-promise-reject-errors
      reject(
        signals.find((s) => s.aborted)?.reason ??
          new DOMException('Text initialization was aborted', 'AbortError'),
      )
    }
    if (signals.some((s) => s.aborted)) {
      aborted()
      return
    }
    for (const s of signals) s.addEventListener('abort', aborted, { once: true })
    void Promise.resolve((document.fonts as FontFaceSet | undefined)?.ready)
      .finally(cleanup)
      .then(() => {
        resolve()
      }, reject)
  })
}
