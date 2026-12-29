import { DataTexture, FloatType, type BufferGeometry, type Mesh, type Node } from 'three/webgpu'
import { textureLoad, uvec2 } from 'three/tsl'

// Texels a row, two a label. Every WebGPU device takes a texture this wide.
const WIDTH = 2048

const maps = /* @__PURE__ */ new WeakMap<BufferGeometry, DataTexture>()

/** A batch's transforms in a float texture, copied again once a label has moved. */
function transformMap(geometry: BufferGeometry): DataTexture {
  const { array, version } = geometry.getAttribute('sdfGroupTransforms') as {
    readonly array: ArrayLike<number>
    readonly version: number
  }
  let map = maps.get(geometry)
  if (!map) {
    const texels = array.length / 4
    const width = Math.min(texels, WIDTH)
    const rows = Math.ceil(texels / WIDTH)
    const created = new DataTexture(
      new Float32Array(width * rows * 4),
      width,
      rows,
      undefined,
      FloatType,
    )
    geometry.addEventListener('dispose', () => created.dispose())
    maps.set(geometry, (map = created))
  }
  if (map.userData['copied'] !== version) {
    map.userData['copied'] = version
    ;(map.image.data as Float32Array).set(array)
    map.needsUpdate = true
  }
  return map
}

/**
 * @internal The labels' transforms for vertex shaders that cannot read the storage buffer of a
 * batch: those of compatibility-mode WebGPU, which older Android phones get.
 */
export const transforms = (
  geometry: BufferGeometry,
): { element(slot: Node<'uint'>): Node<'vec4'> } => ({
  element: (slot) =>
    textureLoad(transformMap(geometry), uvec2(slot.mod(WIDTH), slot.div(WIDTH))).onObjectUpdate(
      ({ object }) => transformMap((object as Mesh).geometry),
    ),
})
