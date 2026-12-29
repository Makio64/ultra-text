interface FakeFace {
  readonly family: string
  readonly loaded: Promise<unknown>
  status: FontFaceLoadStatus
  end: (error?: DOMException) => void
}

/** A `document.fonts` whose faces load, fail or stay away on command. */
export class FakeFontSet extends EventTarget {
  readonly faces: FakeFace[] = []
  status: FontFaceSetLoadStatus = 'loaded'
  ready: Promise<unknown> = Promise.resolve()
  #ready: () => void = () => undefined

  static install(): FakeFontSet {
    const fonts = new FakeFontSet()
    Object.defineProperty(document, 'fonts', { configurable: true, value: fonts })
    return fonts
  }

  get size(): number {
    return this.faces.length
  }

  [Symbol.iterator](): Iterator<FakeFace> {
    return this.faces[Symbol.iterator]()
  }

  /** Adds a face whose file has been asked for. */
  request(family: string): FakeFace {
    let end!: FakeFace['end']
    const loaded = new Promise<void>((resolve, reject) => {
      end = (error) => {
        if (error) reject(error)
        else resolve()
      }
    })
    loaded.catch(() => undefined)
    const face: FakeFace = { family, loaded, status: 'loading', end }
    this.faces.push(face)
    if (this.status === 'loaded') {
      this.status = 'loading'
      this.ready = new Promise<void>((resolve) => {
        this.#ready = resolve
      })
    }
    return face
  }

  /** The answer for a face; the events come when no other face is loading. */
  settle(face: FakeFace, status: 'loaded' | 'error'): void {
    face.status = status
    face.end(
      status === 'error'
        ? new DOMException('A network error occurred.', 'NetworkError')
        : undefined,
    )
    if (this.faces.some((other) => other.status === 'loading')) return
    this.status = 'loaded'
    this.#ready()
    this.dispatchEvent(new Event('loadingdone'))
  }

  load(font: string): Promise<unknown> {
    return Promise.all(this.#of(font).map((face) => face.loaded))
  }

  check(font: string): boolean {
    return this.#of(font).every((face) => face.status === 'loaded')
  }

  #of(font: string): FakeFace[] {
    return this.faces.filter((face) => font.includes(face.family))
  }
}
