import {
  DirectionalLight,
  LinearFilter,
  Mesh,
  PerspectiveCamera,
  PlaneGeometry,
  RenderTarget,
  Scene,
  StorageBufferAttribute,
  Texture,
  type WebGPURenderer,
  WGSLNodeBuilder,
  type BufferGeometry,
  type Material,
  type Node,
  type NodeMaterial,
} from 'three/webgpu'
import {
  mrt,
  normalGeometry,
  normalLocal,
  normalView,
  output,
  overrideNode,
  positionLocal,
  positionPrevious,
  positionView,
  vec3,
  vec4,
  velocity,
} from 'three/tsl'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'

import { TextDecorationMaterial } from '../src/text/decorations.js'
import { createBatchedGlyphGeometry } from '../src/text/geometry.js'
import type { GlyphKeepHook } from '../src/text/GlyphTextMaterial.js'
import { createRectMaterial } from '../src/text/RectMaterial.js'
import { SdfTextMaterial, type SdfTextMaterialOptions } from '../src/text/SdfTextMaterial.js'
import { attributeStorage } from '../src/text/storageNode.js'
import type { DomLayoutSnapshot, GlyphSlot, SdfAtlas } from '../src/types.js'
import { WindfoilMaterial } from '../src/windfoil/WindfoilMaterial.js'
import { disposeShaderRenderer, shaderRenderer } from './helpers/wgsl-build.js'

let renderer: WebGPURenderer
beforeEach(() => {
  renderer = shaderRenderer()
})
afterEach(async () => {
  await disposeShaderRenderer(renderer)
})

/** The WGSL of `material` in a pass that writes the picture and one more output. */
function shaders(
  material: NodeMaterial,
  second: 'velocity' | 'normal',
  geometry: BufferGeometry = new PlaneGeometry(),
) {
  const target = new RenderTarget(4, 4, { count: 2 })
  target.textures[0]!.name = 'output'
  target.textures[1]!.name = second
  renderer.setRenderTarget(target)
  renderer.setMRT(
    mrt(second === 'velocity' ? { output, velocity } : { output, normal: normalView }),
  )
  const scene = new Scene()
  const camera = new PerspectiveCamera()
  const light = new DirectionalLight()
  light.castShadow = true
  const mesh = new Mesh(geometry, material)
  scene.add(mesh, light)
  const builder = new WGSLNodeBuilder(mesh, renderer) as unknown as {
    scene: Scene
    camera: PerspectiveCamera
    material: Material
    lightsNode: unknown
    context: { material: Material }
    build(): void
    getAttributesArray(): { name: string }[]
    vertexShader: string
    fragmentShader: string
  }
  builder.scene = scene
  builder.camera = camera
  builder.material = material
  builder.context.material = material
  if (material.lights) {
    const lights = renderer.lighting.getNode(scene)
    lights.setLights([light])
    builder.lightsNode = lights
  }
  try {
    builder.build()
    return builder
  } finally {
    geometry.dispose()
    material.dispose()
    target.dispose()
  }
}
const vertexWgsl = (material: NodeMaterial, second: 'velocity' | 'normal') =>
  shaders(material, second).vertexShader

const sdf = (options: Partial<SdfTextMaterialOptions> = {}) =>
  new SdfTextMaterial({
    atlas: new Texture(),
    atlasWidth: 64,
    atlasHeight: 64,
    pxRange: 8,
    ...options,
  })
const windfoil = (
  options: { keepGlyph?: GlyphKeepHook; vertex?: SdfTextMaterialOptions['vertex'] } = {},
) =>
  new WindfoilMaterial({
    curves: attributeStorage(
      new StorageBufferAttribute(new Float32Array(12), 2),
      'vec2',
    ).toReadOnly(),
    rows: attributeStorage(
      new StorageBufferAttribute(new Uint32Array([0, 1, 0, 0, 0, 0]), 1),
      'uint',
    ).toReadOnly(),
    ...options,
  })
const keepGlyph: GlyphKeepHook = (anchor) => anchor.x.greaterThan(0)

const materials: Record<string, () => NodeMaterial> = {
  'SDF text': () => sdf(),
  'SDF text with motion': () => sdf({ motion: { mode: 'offset' } }),
  'SDF text with a vertex hook': () => sdf({ vertex: ({ position }) => position }),
  'SDF text with the size switch': () => sdf({ keepGlyph }),
  'curve text': () => windfoil(),
  'curve text with the size switch': () => windfoil({ keepGlyph }),
  underlines: () => new TextDecorationMaterial({}),
  backgrounds: () => createRectMaterial(false),
  'a cloned background': () => createRectMaterial(false).clone(),
  'backgrounds that take shadows': () => createRectMaterial(true),
}

/** The last value the shader gives a varying. */
const given = (wgsl: string, name: string) =>
  [...wgsl.matchAll(new RegExp(`varyings\\.${name} = (.*);`, 'g'))].at(-1)?.[1]
/** A value with its variables written out, so that those of two shaders compare. */
const written = (wgsl: string, value: string): string =>
  value
    .replace(/node(Const|Var)\d+/g, (name) =>
      written(wgsl, wgsl.split(`${name} = `).at(-1)!.split(';')[0]!),
    )
    .replace(/varyings\.|(?<=nodeUniform)\d+/g, '')

// Three's `velocity`, which TRAA and motion blur read, is the way of each vertex from
// `positionPrevious` to `positionLocal` with the matrices of the two frames.
describe('motion vectors', () => {
  it.each(Object.keys(materials))('start where the vertex is now: %s', (name) => {
    const wgsl = vertexWgsl(materials[name]!(), 'velocity')
    const place = given(wgsl, 'positionLocal')!
    expect(place).not.toBe('vec3<f32>( 0.0, 0.0, 0.0 )')
    expect(['varyings.positionLocal', place]).toContain(given(wgsl, 'positionPrevious'))
  })

  // Two passes can share a depth buffer: the second one loses ink if its last digits differ.
  it.each(Object.keys(materials))('leave what is drawn as in every other pass: %s', (name) => {
    const [plain, moving] = (['normal', 'velocity'] as const).map((second) => {
      const wgsl = vertexWgsl(materials[name]!(), second)
      return written(wgsl, given(wgsl, 'builtinClipSpace')!)
    })
    expect(moving).toBe(plain)
  })

  const vertex = ({ position }: { position: Node<'vec3'> }) => {
    positionPrevious.assign(position.sub(0.25))
    return position
  }

  it('start where a vertex hook puts them', () => {
    const start = (material: NodeMaterial) =>
      given(vertexWgsl(material, 'velocity'), 'positionPrevious')
    expect(start(sdf({ vertex }))).toContain('0.25')
    expect(start(windfoil({ vertex }))).toContain('0.25')
    // Three writes the corner of the quad once more behind the switch.
    expect(start(sdf({ vertex, keepGlyph }))).toBe('varyings.positionLocal')
  })

  /** What `velocity` takes for the place of a pixel now and before, in the object. */
  const places = (material: NodeMaterial) => {
    const { fragmentShader } = shaders(material, 'velocity')
    return [...fragmentShader.matchAll(/\* vec4<f32>\( (\w+), 1\.0 \) \);/g)].map(([, name]) =>
      written(fragmentShader, name!),
    )
  }

  it('follow labels that face the camera', () => {
    const label = (options: Partial<SdfTextMaterialOptions>) =>
      sdf({ castShadow: false, ...options })
    expect(places(label({ billboard: false }))).toEqual(['positionLocal', 'positionPrevious'])
    // The view matrix turns the label back into the world: the camera's world matrix can hold a
    // scale, which the view matrix leaves out.
    const now: unknown = expect.stringMatching(
      /positionLocal\.xy\.x .* \* render\.cameraViewMatrix/,
    )
    const before: unknown = expect.stringMatching(
      /positionPrevious\.xy\.x .* \* render\.cameraViewMatrix/,
    )
    expect(places(label({ billboard: true }))).toEqual([now, now])
    expect(places(label({ billboard: true, vertex }))).toEqual([now, before])
    expect(shaders(label({ billboard: true }), 'velocity').fragmentShader).not.toContain(
      'cameraWorldMatrix',
    )
  })

  it("are those of the label in an app's own override of them", () => {
    const own = (billboard: boolean) => {
      const material = sdf({ billboard, castShadow: false })
      material.contextNode = overrideNode(velocity, () => velocity.mul(0.125))
      return material
    }
    for (const billboard of [false, true]) {
      expect(shaders(own(billboard), 'velocity').fragmentShader).toContain('0.125')
      expect(places(own(billboard))).toEqual(places(sdf({ billboard, castShadow: false })))
    }
  })

  // Fog, logarithmic depth and clipping groups ask for the place too, from the fragment stage. That
  // cannot write what it is given: the whole pass would be lost.
  it('leave labels that face the camera as they are in every other pass', () => {
    const fill = () => vec4(positionView.add(positionLocal), 1)
    const [plain, moving] = (['normal', 'velocity'] as const).map((second) =>
      shaders(sdf({ billboard: true, castShadow: false, fill }), second),
    ) as [ReturnType<typeof shaders>, ReturnType<typeof shaders>]
    for (const name of ['v_positionView', 'positionLocal', 'builtinClipSpace']) {
      const value = written(plain.vertexShader, given(plain.vertexShader, name)!)
      expect(value).not.toBe('undefined')
      expect(written(moving.vertexShader, given(moving.vertexShader, name)!)).toBe(value)
    }
    // Worked out once more in the vertex stage, for whatever use, it can get other last digits.
    const times = (wgsl: string) => wgsl.split('modelViewMatrix[').length
    expect(times(moving.vertexShader)).toBe(times(plain.vertexShader))
    expect(moving.fragmentShader).toContain('v_positionView')
    expect(moving.fragmentShader).not.toMatch(/position(Local|Previous) = /)
  })

  it.each(Object.keys(materials))('cost nothing in another pass: %s', (name) => {
    expect(vertexWgsl(materials[name]!(), 'normal')).not.toContain('positionPrevious')
  })
})

// Text can have eight vertex buffers in every pass, and WebGPU draws nothing with nine: a pass with
// normals, as for GTAO or SSR, lost such text and in its first frame everything else.
describe('normals', () => {
  const texts = Object.keys(materials).filter((name) => name.includes('text'))
  const buffers = (...args: Parameters<typeof shaders>) =>
    shaders(...args)
      .getAttributesArray()
      .map(({ name }) => name)

  it.each(texts)('take no vertex buffer: %s', (name) => {
    const plain = buffers(materials[name]!(), 'velocity')
    expect(plain).toContain('position')
    expect(buffers(materials[name]!(), 'normal')).toEqual(plain)
  })

  it.each(['motion', 'vertex'])('leave room for the labels of a TextBatch with %s', (option) => {
    const slot = { key: 'a', character: 'a', fontKey: 'face', u0: 0, v0: 0, u1: 0.5, v1: 0.5 }
    const plane = { planeX0: 0, planeY0: 0, planeX1: 10, planeY1: 10, descent: 2, advance: 10 }
    const glyphs = new Map<string, GlyphSlot>([['a', { ...slot, ...plane }]])
    const texture = new Texture()
    texture.minFilter = LinearFilter
    texture.generateMipmaps = false
    const atlas: SdfAtlas = {
      ...{ texture, width: 64, height: 64, pxRange: 8, bakeSize: 32, glyphs, mode: 'cpu' },
      dispose: () => undefined,
    }
    const label: DomLayoutSnapshot = {
      width: 100,
      height: 40,
      lineCount: 1,
      atlasSignature: 'a',
      rects: [],
      blocks: [],
      requests: [],
      glyphs: [
        {
          glyphKey: 'a',
          fontSize: 10,
          originX: 0,
          lineBottom: 10,
          advance: 10,
          block: 0,
          breakBefore: 'none',
          clip: [0, 0, 100, 40],
          color: [1, 1, 1, 1],
          sequence: 0,
          z: 1,
        },
      ],
    }
    // As the batch asks for it: each letter keeps its clip and its place in the order.
    const { geometry } = createBatchedGlyphGeometry([label], atlas, [{}], 18, {
      omitUnclipped: false,
      omitZeroMeta: false,
    })
    const material = sdf(
      option === 'motion'
        ? { atlas: texture, motion: { mode: 'offset' } }
        : { atlas: texture, vertex: ({ position }) => position },
    )
    expect(buffers(material, 'normal', geometry)).toHaveLength(8)
  })

  it('point out of the plane of the text', () => {
    for (const material of [sdf(), windfoil()]) {
      const wgsl = vertexWgsl(material, 'normal')
      const normal = written(wgsl, given(wgsl, 'v_normalViewGeometry')!)
      expect(normal).toContain('normalLocal')
      expect(wgsl).toContain('normalLocal = vec3<f32>( 0.0, 0.0, 1.0 );')
    }
  })

  it('take no vertex buffer in a fill or a vertex hook either', () => {
    const plain = buffers(sdf(), 'velocity')
    expect(buffers(sdf({ fill: () => vec4(normalView, 1) }), 'velocity')).toEqual(plain)
    const vertex = ({ position }: { position: Node<'vec3'> }) => position.add(normalLocal.mul(3))
    expect(buffers(sdf({ vertex }), 'velocity')).toEqual(plain)
    expect(buffers(sdf({ vertex }), 'normal')).toEqual(plain)
  })

  it("are those of an app's own override of them", () => {
    const material = sdf()
    material.contextNode = overrideNode(normalGeometry, () => vec3(0, 0.6, 0.8))
    expect(vertexWgsl(material, 'normal')).toContain('normalLocal = vec3<f32>( 0.0, 0.6, 0.8 );')
  })
})
