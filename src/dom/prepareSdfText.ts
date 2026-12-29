import { Group, Mesh, type Object3D, type WebGPURenderer } from 'three/webgpu'

import type { DomSdfOptions, PrepareSdfTextOptions, PreparedSdfText } from '../types.js'
import { DomSdf, takeSdfContent } from './DomSdf.js'

/**
 * Capture static text ahead of use. New copies share the original geometry,
 * materials and atlas, with independent object transforms and visibility.
 * Prepare again if the source, its CSS, or the available fonts change: a web font that
 * failed or did not answer within 3 s is drawn in its CSS fallback, and stays so.
 */
export async function prepareSdfText(
  renderer: WebGPURenderer,
  source: HTMLElement,
  options: PrepareSdfTextOptions = {},
): Promise<PreparedSdfText> {
  const input: DomSdfOptions = { ...options }
  if (
    (input.textBackend && input.textBackend !== 'sdf') ||
    input.motion ||
    input.observe ||
    input.selectable ||
    input.reflowable ||
    input.renderBundle ||
    input.onChange ||
    input.onError
  ) {
    throw new Error('prepareSdfText: only static SDF options are supported')
  }
  input.observe = false
  const capture = await DomSdf.create(renderer, source, input)
  try {
    input.signal?.throwIfAborted()
    return prepared(capture.width, capture.height, capture.stats, capture[takeSdfContent]())
  } finally {
    // Drop the DOM source, pending work, layout snapshot and edit caches.
    capture.dispose()
  }
}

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

function prepared(
  width: number,
  height: number,
  stats: PreparedSdfText['stats'],
  resources: ReturnType<DomSdf[typeof takeSdfContent]>,
): PreparedSdfText {
  const capture: Capture = { retired: false, references: 1, resources }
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
