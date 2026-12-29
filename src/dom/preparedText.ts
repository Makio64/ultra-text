import { Group, Mesh, type Object3D } from 'three/webgpu'

import type { PreparedSdfText } from '../types.js'
import type { DomSdf, takeSdfContent } from './DomSdf.js'

interface Capture {
  retired: boolean
  references: number
  resources: ReturnType<DomSdf[typeof takeSdfContent]> | null
}

function release(capture: Capture): void {
  if (--capture.references !== 0) return
  const resources = capture.resources!
  capture.resources = null
  try {
    resources.disposeMeshes()
  } finally {
    resources.atlas?.dispose()
  }
}

// DomSdf generates only meshes and groups. Mesh.clone() constructs a temporary
// geometry and material before replacing them. Start with the shared pair and
// copy Three's object state, recording ownership in the same traversal.
function duplicate(source: Object3D, owned: Object3D[], generated?: Object3D[]): Object3D {
  if (generated && !generated.includes(source)) return source.clone()
  const copy: Object3D =
    source instanceof Mesh ? new Mesh(source.geometry, source.material) : new Group()
  copy.copy(source, false)
  owned.push(copy)
  for (const child of source.children) copy.add(duplicate(child, owned, generated))
  return copy
}

// One class across all prepared owners keeps creating many different labels cheap.
class Copy extends Group {
  #owned: Object3D[] = []
  #capture: Capture | null

  constructor(capture: Capture, template?: Object3D) {
    super()
    if (capture.retired) throw new Error('PreparedSdfText: this capture is disposed')
    if (template) this.add(duplicate(template, this.#owned))
    capture.references++
    this.#capture = capture
  }

  override clone(recursive = true): this {
    if (!this.#capture) throw new Error('PreparedSdfText: this group is disposed')
    const copy = new Copy(this.#capture) as this
    try {
      copy.copy(this, false)
      if (recursive) {
        for (const child of this.children) copy.add(duplicate(child, copy.#owned, this.#owned))
      }
      return copy
    } catch (error) {
      // duplicate() attaches a generated subtree only after all its children succeed.
      for (const root of copy.#owned) if (!root.parent) rollbackCopies(root)
      rollbackCopies(copy)
      throw error
    }
  }

  override dispose(): void {
    const capture = this.#capture
    if (!capture) return
    this.#capture = null
    try {
      // r187's RenderObject listens to each mesh, not the enclosing group.
      // Object disposal releases renderer bindings without freeing shared data.
      for (const object of this.#owned) {
        object.removeFromParent()
        object.dispose()
      }
      super.dispose()
    } finally {
      this.#owned.length = 0
      release(capture)
    }
  }
}

// A failed clone never reaches its caller. Release nested prepared groups before
// disposing their parent detaches generated meshes. Leave other objects alone.
function rollbackCopies(root: Object3D): void {
  for (const child of root.children) rollbackCopies(child)
  if (root instanceof Copy) root.dispose()
}

/**
 * @internal The copies of a finished capture. `prepareSdfText` loads this, and hands over what this
 * file must not import: with DomSdf in it, a bundler that splits code would load DomSdf at the
 * start of every app.
 */
export function prepared(source: DomSdf, take: typeof takeSdfContent): PreparedSdfText {
  // The size and the numbers are gone once the content is taken.
  const { width, height, stats } = source
  const capture: Capture = { retired: false, references: 1, resources: source[take]() }
  return {
    width,
    height,
    stats,
    create() {
      return new Copy(capture, capture.resources?.root)
    },
    dispose() {
      if (capture.retired) return
      capture.retired = true
      release(capture)
    },
  }
}
