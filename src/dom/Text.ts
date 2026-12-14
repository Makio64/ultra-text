import type { WebGPURenderer } from 'three/webgpu'

import type { DomSdfOptions, TextClass, TextCss, TextOptions } from '../types.js'
import { DomSdf, estimateAtlasTexels, type DomSdfRebuildOptions } from './DomSdf.js'
import { allFontsLoaded } from './fontCanvas.js'
import {
  classNames,
  copyTextOptions,
  createTextSource,
  cssDeclarations,
  waitForHostFonts,
} from './textHost.js'

export class Text extends DomSdf {
  declare readonly options: Readonly<TextOptions>
  readonly ready: Promise<this>
  protected override readonly pageBackdrop = false
  #h: HTMLElement
  #a = new AbortController()
  #d = false
  #r = 0
  #i = false

  constructor(message: string, options: TextOptions) {
    const input = copyTextOptions(options)
    const [parent, host, source] = createTextSource(message, input)
    super(input.renderer, source, input)
    this.name = 'ultra-text string text'
    this.#h = host
    try {
      parent.append(host)
    } catch (error) {
      this.dispose()
      throw error
    }
    this.ready = this.#p()
  }

  static override create(message: string, options: TextOptions): Promise<Text>
  static override create(
    renderer: WebGPURenderer,
    source: HTMLElement,
    options?: DomSdfOptions,
  ): Promise<DomSdf>
  static override async create(
    messageOrRenderer: string | WebGPURenderer,
    optionsOrSource: TextOptions | HTMLElement,
    maybeOptions?: DomSdfOptions,
  ): Promise<DomSdf> {
    if (typeof messageOrRenderer === 'string') {
      return new Text(messageOrRenderer, optionsOrSource as TextOptions).ready
    }
    return super.create(messageOrRenderer, optionsOrSource as HTMLElement, maybeOptions)
  }

  async #p(): Promise<this> {
    try {
      let revision = await this.#wf()
      this.#i = true
      let initial: Promise<void>
      try {
        initial = this.initialize()
      } finally {
        this.#i = false
      }
      await initial
      while (revision !== this.#r) {
        revision = await this.#wf()
        await super.rebuild()
      }
      this.#a.signal.throwIfAborted()
      this.options.signal?.throwIfAborted()
      return this
    } catch (error) {
      this.dispose()
      throw error
    }
  }

  async #wf(): Promise<number> {
    let revision: number
    do {
      revision = this.#r
      const doc = this.source.ownerDocument
      if (allFontsLoaded(doc)) {
        await Promise.resolve()
        this.#a.signal.throwIfAborted()
        this.options.signal?.throwIfAborted()
      } else {
        this.source.getBoundingClientRect()
        // Layout can start a web font request. Compile the initial SDF
        // passes while the font loads.
        const opts = this.options
        if (
          revision === 0 &&
          (doc.fonts as FontFaceSet | undefined)?.status === 'loading' &&
          (opts.textBackend ?? 'sdf') === 'sdf' &&
          !opts.sharedAtlas &&
          opts.atlasMode !== 'cpu'
        ) {
          const padding = opts.padding ?? 12
          try {
            DomSdf.prewarmGpu(this.renderer, {
              atlasMode: opts.atlasMode ?? 'auto',
              padding,
              quality: opts.quality ?? 'standard',
              expectedTexels: estimateAtlasTexels(this.source, opts.bakeSize ?? 96, padding),
              signal: opts.signal ? AbortSignal.any([this.#a.signal, opts.signal]) : this.#a.signal,
            })
          } catch {
            // Prewarming is speculative; rendering falls back to lazy initialization.
          }
        }
        await waitForHostFonts(doc, [
          this.#a.signal,
          ...(this.options.signal ? [this.options.signal] : []),
        ])
      }
    } while (revision !== this.#r)
    return revision
  }

  get text(): string {
    return this.source.textContent
  }

  set text(message: string) {
    this.#l()
    this.source.textContent = message
  }

  setCss(css: TextCss): this {
    this.#l()
    this.source.style.cssText = cssDeclarations(this.source.ownerDocument, css)
    return this
  }

  setClass(cssClass: TextClass): this {
    this.#l()
    this.source.className = classNames(cssClass)
    if (this.options.selectable) this.source.classList.add('sdf-selectable')
    return this
  }

  override async rebuild(options: DomSdfRebuildOptions = {}): Promise<void> {
    if (!this.#i) await this.ready
    await super.rebuild(options)
  }

  #l(): void {
    if (this.#d) throw new Error('Text: this instance is disposed')
    this.#r++
  }

  override dispose(): void {
    if (this.#d) return
    this.#d = true
    this.#a.abort(new DOMException('The Text instance was disposed', 'AbortError'))
    super.dispose()
    this.#h.remove()
  }
}
