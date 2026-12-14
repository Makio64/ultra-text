import type { WebGPURenderer } from 'three/webgpu'

import type {
  DomSlugOptions,
  DomSlugRebuildOptions,
  SlugTextOptions,
  TextClass,
  TextCss,
} from '../types.js'
import { DomSlug } from './DomSlug.js'
import { allFontsLoaded } from './fontCanvas.js'
import {
  classNames,
  copyTextOptions,
  createTextSource,
  cssDeclarations,
  waitForHostFonts,
} from './textHost.js'

export class SlugText extends DomSlug {
  declare readonly options: Readonly<SlugTextOptions>
  readonly ready: Promise<this>
  protected override readonly pageBackdrop = false
  #h: HTMLElement
  #a = new AbortController()
  #d = false
  #r = 0
  #i = false

  constructor(message: string, options: SlugTextOptions) {
    const input = copyTextOptions(options)
    const [parent, host, source] = createTextSource(message, input)
    super(input.renderer, source, input)
    this.name = 'ultra-text slug string text'
    this.#h = host
    try {
      parent.append(host)
    } catch (error) {
      this.dispose()
      throw error
    }
    this.ready = this.#p()
  }

  static override create(message: string, options: SlugTextOptions): Promise<SlugText>
  static override create(
    renderer: WebGPURenderer,
    source: HTMLElement,
    options?: DomSlugOptions,
  ): Promise<DomSlug>
  static override async create(
    messageOrRenderer: string | WebGPURenderer,
    optionsOrSource: SlugTextOptions | HTMLElement,
    maybeOptions?: DomSlugOptions,
  ): Promise<DomSlug> {
    if (typeof messageOrRenderer === 'string') {
      const instance = new SlugText(messageOrRenderer, optionsOrSource as SlugTextOptions)
      return instance.ready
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

  override async rebuild(options: DomSlugRebuildOptions = {}): Promise<void> {
    if (!this.#i) await this.ready
    await super.rebuild(options)
  }

  #l(): void {
    if (this.#d) throw new Error('SlugText: this instance is disposed')
    this.#r++
  }

  override dispose(): void {
    if (this.#d) return
    this.#d = true
    this.#a.abort(new DOMException('The SlugText instance was disposed', 'AbortError'))
    super.dispose()
    this.#h.remove()
  }
}
