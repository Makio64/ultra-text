import { createHash } from 'node:crypto'
import {
  GLSLNodeBuilder,
  InstancedBufferAttribute,
  InstancedBufferGeometry,
  LinearFilter,
  LinearMipmapLinearFilter,
  Mesh,
  MeshBasicNodeMaterial,
  OrthographicCamera,
  Scene,
  Texture,
  WebGPURenderer,
  WGSLNodeBuilder,
  Node,
  type Material,
  type NodeBuilder,
} from 'three/webgpu'
import { float, nodeObject, vec3, vec4 } from 'three/tsl'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { TextDecorationMaterial } from '../src/text/decorations.js'
import { SdfTextMaterial, type SdfTextMaterialOptions } from '../src/text/SdfTextMaterial.js'
import { TextTone, resolveTextTone } from '../src/text/tone.js'
import {
  createBatchedGlyphGeometry,
  createGlyphGeometry,
  updateGlyphGeometry,
} from '../src/text/geometry.js'
import { UNIFORM_DEPTH } from '../src/text/geometryUtils.js'
import type { DomLayoutSnapshot, SdfAtlas, TextFill, TextVertex } from '../src/types.js'
import baseline from './fixtures/sdf-shader-baseline.json'
import { drawInto } from './helpers/multi-target.js'
import { readyForShaderGeneration } from './helpers/shader-renderer.js'

const hash = (text: string) => createHash('sha256').update(text).digest('hex')
// The intended changes since the baseline, written back as recorded: the UV footprint became
// the length of each axis's screen gradient instead of `fwidth()`, which read text turned in
// its plane up to √2 small; its floor dropped from 1e-5 to 1e-9 (1e-18 on the squared
// gradient), which had blurred edges under strong magnification; and the coverage ramp became
// linear with its foot at zero instead of a smoothstep around zero.
const asRecorded = (shader: string) =>
  shader
    .replaceAll(
      'inverseSqrt( max( ( ( dpdx( vUltraSdfUv ) * dpdx( vUltraSdfUv ) ) + ( - dpdy( vUltraSdfUv ) * - dpdy( vUltraSdfUv ) ) ), vec2<f32>( 1e-18 ) ) )',
      '( vec2<f32>( 1.0, 1.0 ) / max( fwidth( vUltraSdfUv ), vec2<f32>( 1e-9 ) ) )',
    )
    .replaceAll(
      'inversesqrt( max( ( ( dFdx( vUltraSdfUv ) * dFdx( vUltraSdfUv ) ) + ( dFdy( vUltraSdfUv ) * dFdy( vUltraSdfUv ) ) ), 1e-18 ) )',
      '( vec2( 1.0, 1.0 ) / max( fwidth( vUltraSdfUv ), 1e-9 ) )',
    )
    .replaceAll(/(fwidth\( vUltraSdfUv \), (?:vec2<f32>\( )?)1e-9\b/g, '$10.00001')
    .replaceAll(
      /((?:dpd[xy]|dFd[xy])\( vUltraSdfUv \) \* (?:vec2(?:<f32>)?\( )?)0\.125\b/g,
      '$10.25',
    )
    .replaceAll(/\( (\w+) \* (?:vec2(?:<f32>)?\( )?3\.0(?: \))? \)/g, '$1')
    .replaceAll(
      /min\( \( \( (\w+) \+ 0\.5 \) - (\( \w+ \* .+? \)) \), 0\.0 \)/g,
      'min( ( $1 - $2 ), -0.5 )',
    )
    .replaceAll(
      /clamp\( (\( \( \w+ \* \w+\.[xr] \) \+ \w+ \)), 0\.0, 1\.0 \)/g,
      'smoothstep( -0.5, 0.5, $1 )',
    )
const configurations: Partial<SdfTextMaterialOptions>[] = [
  {},
  { outline: { width: 1 }, dropShadow: {} },
  // Re-recorded when the fill index became a flat varying, which a shader carries only when its
  // fill reads `glyphIndex`: this one does not.
  { fill: ({ uv, color }) => vec4(color.mul(uv.x), 1) },
  { quality: 'high' },
  { textShaping: 'browser' },
  { quality: 'high', outline: { width: 1 }, dropShadow: {} },
  { quality: 'high', outline: { width: 0 }, fill: ({ color }) => vec4(color, 0) },
  {
    quality: 'high',
    outline: { width: 1 },
    dropShadow: {},
    fill: ({ uv, color }) => vec4(color, uv.x.greaterThan(0.5).select(1, 0)),
  },
]

afterEach(() => {
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
})

interface Variant {
  webgl?: boolean
  /** `true`: the material's own shadow mask. `'pass'`: the shader three derives for a shadow map. */
  shadow?: boolean | 'pass'
  /** Adds a companion colour band below the glyph's cell. */
  layer?: boolean
  /**
   * Rows of monochrome shapes from row 16 down: named through the material's `shapeTop`, as
   * a caller passes `SdfAtlas.shapeTop`, or `'texture'` for the tag `buildSdfAtlas` leaves on
   * the atlas texture.
   */
  shapes?: boolean | 'texture'
  /** Draws a batched geometry (`sdfGroupTransforms` + `sdfGroupIndex`). */
  batched?: boolean
  /** Draws a geometry without `sdfTrim`, as a custom geometry would be: whole quads. */
  untrimmed?: boolean
  /** Omits `sdfClip` when unclipped. */
  unclipped?: boolean
  /** Omits `sdfMeta` when static and `z === 0`. */
  zeroMeta?: boolean
  /** Disables shadow casting on the material. */
  castShadow?: boolean
  /** An atlas sampled through mipmaps, as `buildSdfAtlas` makes one with `mipmaps: true`. */
  mipmaps?: boolean
  /** The text material draws wireframe, as an inspector's toggle sets it. */
  wireframe?: boolean
  /** Writes depth, retaining `maskNode` early discard in fragment passes. */
  depthWrite?: boolean
  /** Draws into a target with this many colour outputs instead of the canvas. */
  outputs?: 1 | 2
}

/** A texture sampled at level 0, as `buildSdfAtlas` makes one by default. */
const levelZero = (): Texture =>
  Object.assign(new Texture(), { generateMipmaps: false, minFilter: LinearFilter })

/** Generated vertex and fragment text of one material configuration. */
function generate(options: Partial<SdfTextMaterialOptions>, variant: Variant = {}) {
  vi.stubGlobal('GPUShaderStage', { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 })
  const renderer = readyForShaderGeneration(
    new WebGPURenderer({
      canvas: document.createElement('canvas'),
      forceWebGL: variant.webgl === true,
    }),
  )
  // An app that draws shadows, where a text that casts one needs the full graph.
  renderer.shadowMap.enabled = true
  vi.spyOn(renderer, 'hasFeature').mockReturnValue(false)
  const atlas: SdfAtlas = {
    // The atlas `buildSdfAtlas` returns by default: level 0 only.
    texture: Object.assign(new Texture(), {
      generateMipmaps: variant.mipmaps === true,
      minFilter: variant.mipmaps === true ? LinearMipmapLinearFilter : LinearFilter,
    }),
    width: 64,
    height: 64,
    bakeSize: 32,
    pxRange: 12,
    mode: 'cpu',
    dispose: vi.fn(),
    glyphs: new Map([
      [
        'A',
        {
          key: 'A',
          character: 'A',
          fontKey: 'face',
          u0: 0,
          v0: 0,
          u1: 1,
          v1: variant.layer ? 0.4 : 1,
          planeX0: 0,
          planeY0: 0,
          planeX1: 24,
          planeY1: 32,
          descent: 0,
          advance: 24,
        },
      ],
    ]),
  }
  const snapshot: DomLayoutSnapshot = {
    ...(options.textShaping === 'browser' ? { textShaping: 'browser' } : {}),
    width: 64,
    height: 64,
    lineCount: 1,
    atlasSignature: 'A',
    glyphs: [
      {
        glyphKey: 'A',
        fontSize: 32,
        originX: 0,
        lineBottom: 0,
        advance: 24,
        block: 0,
        breakBefore: 'none',
        clip: [0, 0, 64, 64],
        color: [1, 1, 1, 1],
        sequence: 0,
        z: 0,
      },
    ],
    blocks: [],
    rects: [],
    requests: [],
  }
  const geometry = (
    variant.batched
      ? createBatchedGlyphGeometry([snapshot], atlas, [{ position: [0, 0, 0] }], 0, {
          omitUnclipped: variant.unclipped === true,
          omitZeroMeta: variant.zeroMeta === true,
        })
      : createGlyphGeometry(snapshot, atlas, 0, undefined, {
          omitUnclipped: variant.unclipped === true,
          omitZeroMeta: variant.zeroMeta === true,
        })
  ).geometry
  if (variant.untrimmed) geometry.deleteAttribute('sdfTrim')
  if (variant.shapes === 'texture') atlas.texture.userData['ultraShapeTop'] = 16
  const layer = variant.layer ? new Texture() : null
  const material = new SdfTextMaterial({
    atlas: atlas.texture,
    atlasWidth: 64,
    atlasHeight: 64,
    pxRange: 12,
    ...(variant.shapes === true ? { shapeTop: 16 } : {}),
    ...(layer ? { colorLayer: { texture: layer, top: 32, height: 32 } } : {}),
    ...(variant.castShadow === false ? { castShadow: false } : {}),
    ...options,
  })
  material.wireframe = variant.wireframe === true
  if (variant.depthWrite !== undefined) material.depthWrite = variant.depthWrite
  let selected: Material = material
  if (variant.shadow === 'pass') {
    const nodes = (
      renderer as unknown as {
        _getShadowNodes(source: Material): {
          colorNode: Node<'vec4'> | null
          positionNode: Node<'vec3'> | null
        }
      }
    )._getShadowNodes(material)
    const pass = new MeshBasicNodeMaterial()
    ;(pass as { isShadowPassMaterial?: boolean }).isShadowPassMaterial = true
    pass.colorNode = nodes.colorNode
    pass.positionNode = nodes.positionNode
    selected = pass
  } else if (variant.shadow) {
    material.colorNode = vec4(1)
    material.maskNode = material.maskShadowNode
    material.positionNode = material.castShadowPositionNode
  }
  const mesh = new Mesh(geometry, selected)
  const scene = new Scene()
  scene.add(mesh)
  const target = variant.outputs ? drawInto(renderer, variant.outputs) : null
  const Builder = variant.webgl ? GLSLNodeBuilder : WGSLNodeBuilder
  const builder = new Builder(mesh, renderer) as unknown as {
    scene: Scene
    camera: OrthographicCamera
    material: Material
    context: { material: Material }
    build(): void
    vertexShader: string
    fragmentShader: string
  }
  builder.scene = scene
  builder.camera = new OrthographicCamera(0, 64, 64, 0, 0.1, 100)
  builder.material = selected
  builder.context.material = selected
  try {
    builder.build()
    return { vertex: builder.vertexShader, fragment: builder.fragmentShader }
  } finally {
    geometry.dispose()
    material.dispose()
    if (selected !== material) selected.dispose()
    atlas.texture.dispose()
    layer?.dispose()
    target?.dispose()
    vi.spyOn(renderer, 'setAnimationLoop').mockResolvedValue(undefined)
    void renderer.dispose()
  }
}

/**
 * The value a generated `target = …;` statement assigns, through the `let` three r187 binds a
 * value read more than once to.
 */
function assigned(shader: string, target: string): string | undefined {
  const value = new RegExp(`^\\s*${target.replaceAll('.', '\\.')} = (.*);$`, 'm').exec(shader)?.[1]
  if (value === undefined || !/^\w+$/.test(value)) return value
  return new RegExp(`^\\s*let ${value} = (.*);$`, 'm').exec(shader)?.[1] ?? value
}

/** Names declared twice by `let` in one WGSL scope, which no compiler accepts. */
function redeclared(shader: string): string[] {
  const scopes = [new Set<string>()]
  const duplicates: string[] = []
  for (const token of shader.matchAll(/[{}]|\blet\s+([A-Za-z_]\w*)/g)) {
    if (token[0] === '{') scopes.push(new Set())
    else if (token[0] === '}') scopes.pop()
    else {
      const scope = scopes.at(-1)!
      if (scope.has(token[1]!)) duplicates.push(token[1]!)
      scope.add(token[1]!)
    }
  }
  return duplicates
}

/** The value a generated local is declared with: by `let` in WGSL, by its type in GLSL. */
function declared(shader: string, name: string): string | undefined {
  return new RegExp(`^\\s*(?:let|float|bool) ${name} = (.*);$`, 'm').exec(shader)?.[1]
}

describe('SDF no-colour shader compatibility with the pre-emoji baseline', () => {
  // Hashes of the spelling of the three release in the fixture's `three`: re-recorded when only
  // three's code generation changed the text of the same shaders.
  const cases = [
    ...baseline.cases,
    ...[false, true].flatMap((webgl) =>
      [5, 6, 7].flatMap((index) =>
        [false, true].map((shadow) => ({ webgl, index, shadow, vertex: '', fragment: '' })),
      ),
    ),
  ]
  for (const recorded of cases)
    it(`${recorded.webgl ? 'GLSL' : 'WGSL'} configuration ${recorded.index}, ${recorded.shadow ? 'shadow' : 'beauty'}`, () => {
      // Without a tone the graph is the recorded one: no varying, no uniform, no local of it.
      // A geometry without `sdfTrim` keeps whole quads, and the vertex stage it always had.
      // Beauty passes now fold `insideClip` into `colorNode.a` without `discard;`, while
      // `depthWrite` retains the pre-emoji `maskNode` discard path recorded in the fixture.
      const shader = generate(
        { motion: { mode: 'slide-up' }, ...configurations[recorded.index]!, tone: false },
        { ...recorded, untrimmed: true, depthWrite: !recorded.shadow },
      )
      // The r188 pins include the effects, fill UV and high-quality tap changes.
      if (recorded.vertex) expect(hash(shader.vertex)).toBe(recorded.vertex)
      if (recorded.index === 2) expect(shader.vertex).toContain('vUltraFillUv')
      if (recorded.fragment) expect(hash(asRecorded(shader.fragment))).toBe(recorded.fragment)
      if (!recorded.webgl) expect(redeclared(shader.fragment)).toEqual([])
      if (!recorded.shadow) {
        const beauty = generate(
          { motion: { mode: 'slide-up' }, ...configurations[recorded.index]!, tone: false },
          { ...recorded, untrimmed: true },
        )
        expect(beauty.fragment).not.toContain('discard')
        if (!recorded.webgl) expect(redeclared(beauty.fragment)).toEqual([])
      }
    })
})

describe('SDF shader text by tone', () => {
  const shapes: [string, Partial<SdfTextMaterialOptions>, Variant][] = [
    ['plain text', {}, {}],
    ['high quality', { quality: 'high' }, {}],
    ['an outline and a drop shadow', { outline: { width: 1 }, dropShadow: {} }, {}],
    ['a fill', { fill: ({ uv, color }) => vec4(color.mul(uv.x), 1) }, {}],
    ['a colour layer', {}, { layer: true }],
    ['a colour layer with effects', { outline: { width: 1 }, dropShadow: {} }, { layer: true }],
    ['shape rows', {}, { shapes: true }],
    [
      'shape rows above a colour layer, with effects',
      { quality: 'high', outline: { width: 1 }, dropShadow: {} },
      { layer: true, shapes: true },
    ],
  ]
  const tones: [string, SdfTextMaterialOptions['tone']][] = [
    ['default', undefined],
    ['outline', { model: 'outline' }],
    ['windows', { model: 'windows' }],
    ['dark', { model: 'outline', backdrop: '#000', strength: 0.5 }],
    ['macos', { model: 'macos' }],
    ['off', false],
  ]
  const texts = (
    options: Partial<SdfTextMaterialOptions>,
    variant: Variant,
  ): Record<string, string> =>
    Object.fromEntries(
      tones.map(([name, tone]) => {
        const shader = generate({ ...options, ...(tone === undefined ? {} : { tone }) }, variant)
        return [name, `${shader.vertex}\n${shader.fragment}`]
      }),
    )

  for (const webgl of [false, true])
    it.each(shapes)(
      `${webgl ? 'GLSL' : 'WGSL'}: one text for outline and Windows, more only for macOS, with %s`,
      (_, options, variant) => {
        const beauty = texts(options, { ...variant, webgl })
        // Compatibility-mode devices reject a flat varying that takes the default first vertex.
        if (!webgl) {
          for (const [name, text] of Object.entries(beauty))
            expect(text, name).not.toMatch(/@interpolate\( flat \)/)
          if (variant.shapes)
            expect(beauty['default']).toContain('@interpolate( flat, either ) vUltraShapeGlyph')
        }
        // Recorded pipelines replay on every platform: only the macOS model may add text.
        expect(beauty['outline']).toBe(beauty['default'])
        expect(beauty['windows']).toBe(beauty['default'])
        expect(beauty['dark']).toBe(beauty['default'])
        expect(beauty['macos']).not.toBe(beauty['default'])
        expect(beauty['off']).not.toBe(beauty['default'])
        // The ink terms ride one flat varying, unless a fill supplies the ink per fragment.
        expect(beauty['default']!.includes('vUltraTextTone')).toBe(!options.fill)
        expect(beauty['off']).not.toContain('vUltraTextTone')
        // A shadow map never sees the tone, the dilation or the rise.
        const cast = texts(options, { ...variant, webgl, shadow: true })
        for (const [name] of tones) expect(cast[name], name).toBe(cast['off'])
        expect(cast['off']).not.toContain('vUltraTextTone')
        // Three multiplies that map's silhouette by the alpha of the colour graph. The pass
        // it derives reads the silhouette there too: one text whatever the tone, the macOS
        // model included, with none of the conversion, the dilation or the rise.
        const pass = texts(options, { ...variant, webgl, shadow: 'pass' })
        for (const [name] of tones) {
          expect(pass[name], name).toBe(pass['off'])
          expect(pass[name], name).not.toContain('vUltraTextTone')
          expect(pass[name], name).not.toContain('0.305306011')
        }
      },
    )

  // [what is drawn, options, variant, texture lookups of the beauty pass, of a shadow pass]
  it.each([
    ['plain text', {}, {}, 1, 1],
    ['the macOS model', { tone: { model: 'macos' } }, {}, 1, 1],
    ['high quality', { quality: 'high' }, {}, 4, 1],
    ['high quality in the macOS model', { quality: 'high', tone: { model: 'macos' } }, {}, 4, 1],
    // A shadow map holds the fill's silhouette and its outline ring; a drop shadow casts none.
    // The beauty pass reads each of the fill's four taps once for the outline's silhouette too,
    // and four more for the drop shadow.
    [
      'effects at high quality',
      { quality: 'high', outline: { width: 1 }, dropShadow: {} },
      {},
      8,
      2,
    ],
    ['an outline', { outline: { width: 1 } }, {}, 1, 2],
    ['a colour layer', {}, { layer: true }, 2, 1],
    ['shape rows above a colour layer', {}, { layer: true, shapes: true }, 2, 1],
  ] as [string, Partial<SdfTextMaterialOptions>, Variant, number, number][])(
    'evaluates only the shadow coverage in a shadow pass of %s',
    (_, options, variant, beautyLookups, lookups) => {
      const sampled = (shader: string): number =>
        shader.match(/= textureSample(?:Grad|Level)?\(/g)?.length ?? 0
      const pass = generate(options, { ...variant, shadow: 'pass' }).fragment
      // As many field lookups as the shadow mask alone, and never the colour band's texels.
      expect(sampled(generate(options, variant).fragment)).toBe(beautyLookups)
      expect(sampled(pass)).toBe(lookups)
      expect(sampled(generate(options, { ...variant, shadow: true }).fragment)).toBe(lookups)
      expect(pass.match(/var \w+ : texture_2d<f32>;/g)).toHaveLength(1)
      // No sample at a raised or offset position, and no trace of the beauty graph's inputs.
      expect(pass).not.toMatch(/dpdy\( vUltraSdfUv \) \* vec2<f32>\( \w+ \) \) \)/)
      expect(pass).not.toContain('vUltraShapeGlyph')
      expect(redeclared(pass)).toEqual([])
    },
  )

  it.each(shapes)('declares each WGSL local once with %s', (_, options, variant) => {
    for (const [, tone] of tones) {
      const shader = generate({ ...options, ...(tone === undefined ? {} : { tone }) }, variant)
      expect(redeclared(shader.fragment)).toEqual([])
    }
  })

  it('keeps one text whether or not a threshold is passed', () => {
    for (const layer of [false, true]) {
      const implicit = generate({}, { layer })
      const explicit = generate({ threshold: 0.47, stemDarkening: 0.2 }, { layer })
      expect(explicit).toEqual(implicit)
    }
  })

  it('flags shape rows in toned beauty passes only when shapeTop is present', () => {
    for (const layer of [false, true]) {
      const toned = generate({}, { layer, shapes: true })
      expect(toned.vertex).toContain('vUltraShapeGlyph')
      expect(toned.fragment).toContain('vUltraShapeGlyph')
      // The row is a uniform: another one is the same text.
      expect(generate({ shapeTop: 40 }, { layer })).toEqual(toned)
      // A texture straight from `buildSdfAtlas` names the same rows without the option.
      expect(generate({}, { layer, shapes: 'texture' })).toEqual(toned)
      // Without shapes (`shapeTop: undefined`), no shape varying or mix is emitted.
      const noShapes = generate({ shapeTop: undefined }, { layer })
      expect(generate({}, { layer })).toEqual(noShapes)
      expect(`${noShapes.vertex}\n${noShapes.fragment}`).not.toContain('vUltraShapeGlyph')
      // Without a tone, and in a shadow map, there is no flag at all.
      const untoned = generate({ tone: false }, { layer, shapes: true })
      expect(untoned).toEqual(generate({ tone: false }, { layer }))
      expect(`${untoned.vertex}\n${untoned.fragment}`).not.toContain('vUltraShapeGlyph')
      const cast = generate({}, { layer, shapes: true, shadow: true })
      expect(cast).toEqual(generate({}, { layer, shadow: true }))
      expect(`${cast.vertex}\n${cast.fragment}`).not.toContain('vUltraShapeGlyph')
      // Mipmaps, effects and run motion also omit the flag unless the atlas has shapes.
      for (const [options, variant] of [
        [{}, { mipmaps: true }],
        [{ quality: 'high' }, { mipmaps: true }],
        [{ outline: { width: 1 } }, {}],
        [{ dropShadow: {} }, {}],
        [{ textShaping: 'browser' }, {}],
      ] as [Partial<SdfTextMaterialOptions>, Variant][]) {
        const whole = generate(options, { ...variant, layer })
        expect(`${whole.vertex}\n${whole.fragment}`).not.toContain('vUltraShapeGlyph')
        expect(generate(options, { ...variant, layer, shapes: true }).fragment).toContain(
          'vUltraShapeGlyph',
        )
      }
    }
  })

  it('omits the shape row uniform when shapeTop is undefined and emits it when shaped', () => {
    const material = new SdfTextMaterial({
      atlas: levelZero(),
      atlasWidth: 64,
      atlasHeight: 64,
      pxRange: 12,
    })
    const shaped = new SdfTextMaterial({
      atlas: new Texture(),
      atlasWidth: 64,
      atlasHeight: 64,
      pxRange: 12,
      shapeTop: 16,
    })
    const mipmapped = new SdfTextMaterial({
      atlas: new Texture(),
      atlasWidth: 64,
      atlasHeight: 64,
      pxRange: 12,
    })
    const rows = (target: SdfTextMaterial): number[] => {
      const values: number[] = []
      target.colorNode?.traverse((node) => {
        const value = (node as { isUniformNode?: boolean; value?: unknown }).value
        if ((node as { isUniformNode?: boolean }).isUniformNode && typeof value === 'number')
          values.push(value)
      })
      return values
    }
    try {
      expect(rows(material)).not.toContain(64.5 / 64)
      expect(rows(shaped)).toContain(16.5 / 64)
      expect(rows(mipmapped)).not.toContain(64.5 / 64)
    } finally {
      material.dispose()
      shaped.dispose()
      mipmapped.dispose()
    }
  })

  it('reads the macOS dilation only in the fragment stage of that model', () => {
    const { vertex, fragment } = generate({ tone: { model: 'macos' } })
    const plain = generate({})
    // The rise samples the field through a screen-space derivative of the glyph UV: one more
    // than the two the footprint squares in every model.
    expect(plain.fragment.match(/dpdy\( vUltraSdfUv \)/g)).toHaveLength(2)
    expect(fragment.match(/dpdy\( vUltraSdfUv \)/g)).toHaveLength(3)
    // The same varyings as the other models: nothing of it is computed per vertex. The dilation
    // reads the shape flag first, which only moves that varying's location.
    const varyings = (shader: string) =>
      (shader.match(/@location\( \d+ \).*/g) ?? [])
        .map((line) => line.replace(/@location\( \d+ \) /, ''))
        .sort()
    expect(varyings(vertex)).toEqual(varyings(plain.vertex))
  })

  it('shares high-quality colour shaders across card and hero atlas ranges', () => {
    const draw = (pxRange: number) =>
      generate(
        { quality: 'high', motion: { mode: 'slide-up' }, pxRange },
        { layer: true, mipmaps: true },
      )
    const card = draw(12)
    const hero = draw(32)
    expect(hero.vertex).toBe(card.vertex)
    expect(hero.fragment).toBe(card.fragment)
  })

  it('supersamples high-quality contours over a 4-rook rotated grid (±1/8, ±3/8 px)', () => {
    const high = generate({ quality: 'high' }).fragment
    expect(high).toContain('vec2<f32>( 0.125 )')
    for (const offsets of ['-1.0, -3.0', '3.0, -1.0', '-3.0, 1.0', '1.0, 3.0']) {
      expect(high).toContain(`vec2<f32>( ${offsets} )`)
    }
    const levels = [...high.matchAll(/textureSampleLevel\( [^;]+, (\w+) \)/g)]
    expect(levels).toHaveLength(4)
    expect(new Set(levels.map((sample) => sample[1])).size).toBe(1)
    expect(high.match(/log2\(/g)).toHaveLength(1)
    expect(generate({ quality: 'high' }, { shadow: true }).fragment).not.toContain(
      'textureSampleLevel',
    )
    expect(generate({}).fragment).not.toContain('textureSampleLevel')
  })

  it("measures the footprint by the length of each UV axis's screen gradient", () => {
    // `fwidth()` is the footprint's bounding box: text turned in its plane read up to √2
    // smaller than it is, with a wider ramp and a size gate that moved with the angle.
    for (const webgl of [false, true]) {
      const plain = generate({}, { webgl })
      expect(plain.fragment).not.toContain('fwidth')
      expect(plain.fragment).toMatch(
        /inverse[sS]qrt\( max\( \( \( (\w+\( vUltraSdfUv \)) \* \1 \) \+ \( (-? ?\w+\( vUltraSdfUv \)) \* \2 \) \), (?:vec2<f32>\( )?1e-18(?: \))? \) \)/,
      )
      // Every derivative is written in place: a shared local would renumber the vertex stage's.
      expect(plain.fragment).not.toMatch(/(?:let|vec2) \w+ = -? ?(?:dpd|dFd)[xy]\( vUltraSdfUv \);/)
      // The recorded baseline holds the `fwidth()` form, with the same vertex stage.
      const whole = generate({ tone: false }, { webgl, untrimmed: true })
      expect(asRecorded(whole.fragment)).toContain('fwidth( vUltraSdfUv )')
    }
  })
})

describe('SDF quad trim', () => {
  // The fragment of a trimmed quad, up to the numbering of its locals and uniforms, which the
  // two stages share: the vertex stage's trim takes some of the numbers, and a uniform read
  // in both stages (the range, for a wider trim) is a member of the shared block twice.
  const locals = (shader: string): string => {
    const names = new Map<string, string>()
    return shader
      .replaceAll(
        /\n\s*(nodeUniform\d+ : \w+(<f32>)?,?|(float|vec\d|mat\d|u?int) nodeUniform\d+;)/g,
        '',
      )
      .replaceAll(/\b(nodeConst|nodeVar|nodeUniform)\d+/g, (name, kind: string) => {
        if (!names.has(name)) names.set(name, `${kind}#${String(names.size)}`)
        return names.get(name)!
      })
  }
  const plain: [string, Partial<SdfTextMaterialOptions>, Variant][] = [
    ['plain text', {}, {}],
    ['high quality', { quality: 'high' }, {}],
    ['the macOS model', { tone: { model: 'macos' } }, {}],
    ['a fill', { fill: ({ uv, color }) => vec4(color.mul(uv.x), 1) }, {}],
    ['a colour layer', {}, { layer: true }],
    ['no tone', { tone: false }, {}],
  ]

  it.each(plain)('trims the quad in the vertex stage alone with %s', (_, options, variant) => {
    for (const webgl of [false, true]) {
      const trimmed = generate(options, { ...variant, webgl })
      const whole = generate(options, { ...variant, webgl, untrimmed: true })
      // The geometry decides: its trim is read where it has one, and only per vertex.
      expect(trimmed.vertex).toContain('sdfTrim')
      expect(whole.vertex).not.toContain('sdfTrim')
      expect(locals(trimmed.fragment)).toBe(locals(whole.fragment))
      if (!webgl) expect(redeclared(trimmed.vertex)).toEqual([])
      // A shadow map is trimmed the same way, and samples nothing more for it.
      for (const shadow of [true, 'pass'] as const) {
        const cast = generate(options, { ...variant, webgl, shadow })
        expect(cast.vertex).toContain('sdfTrim')
        const wholeCast = generate(options, { ...variant, webgl, shadow, untrimmed: true })
        expect(locals(cast.fragment)).toBe(locals(wholeCast.fragment))
      }
    }
  })

  it('widens the trim for samples off the fragment, and never in a shadow map', () => {
    // Half the field's range in UV: the range uniform halved, over the slot's UV span.
    const widened = /\* vec2<f32>\( 0\.5 \) \) \/ abs\( /
    // 'high' reads the field a quarter pixel around the fragment: a wider trim, from the range
    // uniform (no atlas-size literal, so atlases of any size share the shader).
    expect(generate({ quality: 'high' }).vertex).toMatch(widened)
    expect(generate({ quality: 'high' }).vertex).not.toMatch(/0\.0078125|0\.015625/)
    // The macOS rise, under 0.006 em, is in the support box itself; plain text samples its own UV.
    expect(generate({ tone: { model: 'macos' } }).vertex).not.toMatch(widened)
    expect(generate({}).vertex).not.toMatch(widened)
    for (const shadow of [true, 'pass'] as const)
      expect(generate({ quality: 'high' }, { shadow }).vertex).toBe(generate({}, { shadow }).vertex)
  })

  it('keeps whole quads over a mipmapped atlas, whose levels blur past the support box', () => {
    for (const quality of ['standard', 'high'] as const) {
      const blurred = generate({ quality }, { mipmaps: true })
      expect(blurred.vertex).not.toContain('sdfTrim')
      expect(blurred).toEqual(generate({ quality }, { mipmaps: true, untrimmed: true }))
    }
  })

  it('keeps whole quads with effects, which reach past the cell, and with run motion', () => {
    for (const options of [
      { outline: { width: 1 } },
      { dropShadow: {} },
      { textShaping: 'browser' },
    ] as Partial<SdfTextMaterialOptions>[]) {
      const shader = generate(options)
      expect(shader.vertex).not.toContain('sdfTrim')
    }
  })

  it('shares the position graph between beauty and shadow, built once per pass', () => {
    const atlas = levelZero()
    const material = new SdfTextMaterial({ atlas, atlasWidth: 64, atlasHeight: 64, pxRange: 12 })
    const moving = new SdfTextMaterial({
      atlas,
      atlasWidth: 64,
      atlasHeight: 64,
      pxRange: 12,
      runMotion: true,
    })
    const mipmapped = new Texture()
    const blurred = new SdfTextMaterial({
      atlas: mipmapped,
      atlasWidth: 64,
      atlasHeight: 64,
      pxRange: 12,
    })
    try {
      // Two passes, one graph: the probes in front of it hand over each pass's geometry.
      const graph = (node: Node | null) => (node as { positionNode?: Node }).positionNode
      expect(material.castShadowPositionNode).not.toBe(material.positionNode)
      expect(graph(material.castShadowPositionNode)).toBe(graph(material.positionNode))
      // Run motion and mipmaps have no trim, and no probe.
      expect(moving.castShadowPositionNode).toBe(moving.positionNode)
      expect(blurred.castShadowPositionNode).toBe(blurred.positionNode)
    } finally {
      material.dispose()
      moving.dispose()
      blurred.dispose()
      atlas.dispose()
      mipmapped.dispose()
    }
  })
})

describe('SDF wireframe', () => {
  // The field's sample, and the clip test (the varyings stay declared: the vertex writes them).
  const samplesField = /\btexture(Sample)?\(/
  const clips = /vUltraTextClip\.[xyzw]/

  it('draws each quad edge in the ink, with no coverage or clip to cut it', () => {
    for (const webgl of [false, true]) {
      const solid = generate({}, { webgl })
      const lines = generate({}, { webgl, wireframe: true })
      // A wireframe rasterizes only the quad's edges: they lie in its padding, where the field
      // reads outside, and the padding reaches past the block's clip. Both vanished the text.
      expect(solid.fragment).toMatch(samplesField)
      expect(solid.fragment).toMatch(clips)
      expect(lines.fragment).not.toMatch(samplesField)
      expect(lines.fragment).not.toMatch(clips)
      expect(lines.fragment).toMatch(/vUltraTextColor\.(xyz|rgb)/)
      // Dark ink is lifted by its luminance to a floor, so black text still draws on black.
      expect(lines.fragment).toMatch(/0\.2126/)
      expect(lines.fragment).toMatch(/\b0\.4\b/)
      expect(solid.fragment).not.toMatch(/0\.2126/)
      // The pass three derives for a shadow map keeps its silhouette.
      expect(generate({}, { webgl, shadow: 'pass', wireframe: true })).toEqual(
        generate({}, { webgl, shadow: 'pass' }),
      )
    }
  })
})

describe('SDF custom fill', () => {
  // Read in the colour and the alpha, so the shadow passes need the index too.
  const fill: TextFill = ({ color, glyphIndex }) => vec4(color.mul(glyphIndex), glyphIndex.mul(0.5))

  it.each([
    ['plain text', {}, {}, 'f32( instanceIndex )'],
    // Run motion feeds the fill only under the size switch; see windfoil-size-switch.test.ts.
    ['browser shaping', { textShaping: 'browser' }, {}, 'f32( instanceIndex )'],
    [
      'effects at high quality',
      { quality: 'high', outline: { width: 1 }, dropShadow: {} },
      {},
      'f32( instanceIndex )',
    ],
    ['a colour layer', {}, { layer: true }, 'f32( instanceIndex )'],
  ] as [string, Partial<SdfTextMaterialOptions>, Variant, string][])(
    'hands the fill its glyph index through a flat varying with %s',
    (_, options, variant, index) => {
      // The index is an integer per instance that callers truncate, as in
      // `uniformArray.element(int(glyphIndex))`. Interpolated, the constant can arrive a hair
      // under itself (Safari's relaxed math on Apple GPUs) and read the previous glyph's entry.
      for (const shadow of [false, true, 'pass'] as const) {
        const shader = generate({ ...options, fill }, { ...variant, shadow })
        expect(assigned(shader.vertex, 'varyings.vUltraFillIndex')).toBe(index)
        expect(shader.fragment).toMatch(
          /@location\( \d+ \) @interpolate\( flat, either \) vUltraFillIndex : f32,/,
        )
        const gl = generate({ ...options, fill }, { ...variant, shadow, webgl: true })
        expect(gl.fragment).toMatch(/^flat +in float vUltraFillIndex;$/m)
      }
    },
  )
})

describe('SDF custom vertex', () => {
  const vertex: TextVertex = ({ position, center, uv, glyphIndex, sequence, rect, clip }) =>
    position.add(
      vec3(
        center.x.mul(0.01).add(uv.x.mul(0.02)).add(rect.z.mul(0.03)),
        center.y.mul(0.01).add(uv.y.mul(0.02)).add(clip.x.mul(0.03)),
        glyphIndex.add(sequence).mul(0.125),
      ),
    )

  it('displaces vertex positions after assigning the un-displaced local clip varying', () => {
    for (const motion of [false, {}] as const) {
      const shader = generate({ vertex, motion })
      expect(shader.vertex).toContain('0.125')
      const localAssign = shader.vertex.indexOf('varyings.vUltraTextLocal =')
      const customZScale = shader.vertex.indexOf('0.125')
      expect(localAssign).toBeGreaterThan(-1)
      expect(customZScale).toBeGreaterThan(localAssign)
    }
  })
})

describe('SDF effects underlay', () => {
  const effects: Partial<SdfTextMaterialOptions> = { outline: { width: 1 }, dropShadow: {} }
  const fill: TextFill = ({ color, uv }) => vec4(color, uv.x)

  it.each([
    ['outline and drop shadow', effects],
    ['outline alone', { outline: { width: 2 } }],
    ['drop shadow alone', { dropShadow: { opacity: 1 } }],
    ['a fill and high quality', { ...effects, quality: 'high', fill }],
    ['a tone', { ...effects, tone: { backdrop: '#ffffff' } }],
    ['no tone', { ...effects, tone: false }],
  ] as [string, Partial<SdfTextMaterialOptions>][])(
    'composes %s for analytic text drawn over it, in the same vertex stage',
    (_, options) => {
      for (const webgl of [false, true]) {
        const single = generate(options, { webgl })
        const underlay = generate({ ...options, underlay: true }, { webgl })
        // The underlay divides by what the fill leaves and floods where the fill covers.
        expect(underlay.fragment).not.toBe(single.fragment)
        expect(underlay.fragment).toMatch(/0\.001/)
        expect(redeclared(underlay.fragment)).toEqual([])
        // Its paint's alpha, the ring's and shadow's, is divided by 1 - k, what the fill drawn
        // over it leaves: k = min(1, coverage x ink alpha x fill alpha), toned as the fill is.
        // Where 1 - k is under 1e-3 the divisor is 1. SDF text drawn alone divides by nothing.
        const divided = /vec4(?:<f32>)?\( .+, \( \w+ \/ (\w+) \) \);$/m
        const divisor = divided.exec(underlay.fragment)?.[1]
        expect(divisor, 'the paint’s alpha divided').toBeDefined()
        const choice = new RegExp(
          `if \\( (\\w+) \\) \\{\\s*${divisor} = 1\\.0;\\s*\\} else \\{\\s*${divisor} = (\\w+);\\s*\\}`,
        ).exec(underlay.fragment)
        expect(choice, 'a divisor of 1 where the fill floods').not.toBeNull()
        const [, flood = '', rest = ''] = choice ?? []
        expect(declared(underlay.fragment, rest)).toMatch(
          /^\( 1\.0 - min\( .*\bvUltraTextColor\.w\b.*, 1\.0 \) \)$/,
        )
        expect(declared(underlay.fragment, flood)).toBe(`( ${rest} < 0.001 )`)
        expect(single.fragment).not.toMatch(divided)
        // Nothing of it is computed per vertex: the same attributes and varyings. A tone's
        // uniforms, which the stages share, may be numbered in another order.
        const inputs = (shader: string) =>
          (shader.match(/@location\( \d+ \).*|^(?:in|out|flat) .*;$/gm) ?? [])
            .map((line) => line.replace(/@location\( \d+ \) /, ''))
            .sort()
        expect(inputs(underlay.vertex)).toEqual(inputs(single.vertex))
      }
    },
  )

  it('keeps the SDF silhouette of fill and ring in shadow maps', () => {
    for (const shadow of [true, 'pass'] as const) {
      const single = generate(effects, { shadow })
      const underlay = generate({ ...effects, underlay: true }, { shadow })
      expect(underlay).toEqual(single)
    }
  })

  it('leaves every shader without the option as it was', () => {
    for (const options of [{}, effects, { ...effects, quality: 'high' as const, fill }])
      expect(generate({ ...options, underlay: false })).toEqual(generate(options))
  })
})

describe('SDF beauty discard-free, saturate, and varying reduction', () => {
  const cases: [string, Partial<SdfTextMaterialOptions>, Variant][] = [
    ['static plain', { motion: false }, {}],
    ['static macOS', { motion: false, tone: { model: 'macos', backdrop: '#000' } }, {}],
    ['static high quality', { motion: false, quality: 'high' }, {}],
    ['static tone off', { motion: false, tone: false }, {}],
    ['static untrimmed', { motion: false }, { untrimmed: true }],
    ['static mipmapped', { motion: false }, { mipmaps: true }],
    ['static browser shaping', { motion: false, textShaping: 'browser' }, {}],
    ['static colour layer', { motion: false }, { layer: true, shapes: true }],
    [
      'static fill without position',
      { motion: false, fill: ({ uv, color }) => vec4(color.mul(uv.x), 1) },
      {},
    ],
    ['animated plain', {}, {}],
    ['effects', { outline: { width: 1 }, dropShadow: {} }, {}],
    [
      'custom vertex',
      {
        motion: false,
        vertex: ({ position }) => position.add(vec3(0, 0, 1)),
      },
      {},
    ],
  ]

  it.each(cases)(
    'emits zero discard in beauty passes for %s while keeping discard on depthWrite, wireframe, and shadow',
    (_, options, variant) => {
      for (const webgl of [false, true]) {
        const beauty = generate(options, { ...variant, webgl })
        expect(beauty.fragment).not.toContain('discard')
        expect(beauty.vertex).not.toContain('tsl_clampWrapping_float')
        expect(beauty.fragment).not.toContain('tsl_clampWrapping_float')
        if (!webgl) {
          expect(redeclared(beauty.vertex)).toEqual([])
          expect(redeclared(beauty.fragment)).toEqual([])
        }
        // Non-vertex-clipped beauty passes must gate colorNode.a to 0 outside insideClip.
        if (options.motion !== false || options.outline || options.dropShadow || options.vertex) {
          if (webgl)
            expect(beauty.fragment).toMatch(/vUltraTextLocal\.x >= vUltraTextClip\.x.*\? .* : 0\.0/)
          else
            expect(beauty.fragment).toMatch(
              /select\( 0\.0, .*, .*vUltraTextLocal\.x >= vUltraTextClip\.x/,
            )
        }

        for (const retained of [
          { ...variant, webgl, depthWrite: true },
          { ...variant, webgl, wireframe: true },
          { ...variant, webgl, shadow: true as const },
          { ...variant, webgl, shadow: 'pass' as const },
        ]) {
          expect(generate(options, retained).fragment).toContain('discard')
        }
      }
    },
  )

  // Three blends only the picture of a pass with several outputs: without `discard`, a glyph's
  // whole quad overwrites the normal under it, and the ambient occlusion shows its box.
  it.each(cases)(
    'keeps discard where a pass has outputs three does not blend, for %s',
    (_, options, variant) => {
      for (const webgl of [false, true]) {
        const several = generate(options, { ...variant, webgl, outputs: 2 })
        expect(several.fragment).toContain('discard')
        // The mask holds the clip, so the fragment reads its varyings again.
        expect(several.fragment).toContain('vUltraTextLocal')
        expect(several.fragment).toContain('vUltraTextClip')
        if (!webgl) {
          expect(redeclared(several.vertex)).toEqual([])
          expect(redeclared(several.fragment)).toEqual([])
        }
        // A pass with the picture alone is blended whole, and stays discard-free.
        const picture = generate(options, { ...variant, webgl, outputs: 1 })
        expect(picture.fragment).not.toContain('discard')
        const canvas = generate(options, { ...variant, webgl })
        expect(picture.vertex.includes('vUltraTextClip')).toBe(
          canvas.vertex.includes('vUltraTextClip'),
        )
      }
    },
  )

  it('clips static non-effect quads in vertex stage and omits unused vUltraTextLocal / vUltraTextClip', () => {
    for (const webgl of [false, true]) {
      for (const options of [
        { motion: false as const },
        { motion: false as const, quality: 'high' as const },
        { motion: false as const, tone: { model: 'macos' as const, backdrop: '#000' } },
        { motion: false as const, textShaping: 'browser' as const },
        {
          motion: false as const,
          fill: ({ uv, color }) => vec4(color.mul(uv.x), 1),
        },
      ] as Partial<SdfTextMaterialOptions>[]) {
        for (const untrimmed of [false, true]) {
          const beauty = generate(options, { webgl, untrimmed })
          expect(beauty.vertex).toContain('sdfClip')
          expect(beauty.vertex).not.toContain('vUltraTextLocal')
          expect(beauty.vertex).not.toContain('vUltraTextClip')
          expect(beauty.fragment).not.toContain('vUltraTextLocal')
          expect(beauty.fragment).not.toContain('vUltraTextClip')
        }
      }

      // A fill that reads `position` retains `vUltraTextLocal`, while vertex clipping still drops `vUltraTextClip`.
      const posFill = generate(
        {
          motion: false,
          fill: ({ position, color }) => vec4(color, position.x),
        },
        { webgl },
      )
      expect(posFill.vertex).toContain('vUltraTextLocal')
      expect(posFill.fragment).toContain('vUltraTextLocal')
      expect(posFill.vertex).not.toContain('vUltraTextClip')
      expect(posFill.fragment).not.toContain('vUltraTextClip')

      // Depth-writing, shadow, animated, and effect passes retain clip varyings.
      for (const [opts, variant] of [
        [{ motion: false }, { depthWrite: true }],
        [{ motion: false }, { shadow: true }],
        [{ motion: false }, { shadow: 'pass' }],
        [{}, {}],
        [{ motion: false, outline: { width: 1 } }, {}],
      ] as [Partial<SdfTextMaterialOptions>, Variant][]) {
        const shader = generate(opts, { ...variant, webgl })
        expect(shader.fragment).toContain('vUltraTextLocal')
        expect(shader.fragment).toContain('vUltraTextClip')
      }
    }
  })

  it('writes vUltraTextLocal for a fill that reads position inside a node traverse() cannot see', () => {
    // Like `@typegpu/three`'s `toTSL()`: builds its input in every stage but keeps it private.
    class OpaqueNode extends Node {
      readonly #inner: Node
      constructor(inner: Node) {
        super('vec4')
        this.#inner = inner
      }
      override setup(builder: NodeBuilder): null {
        this.#inner.build(builder)
        return null
      }
      override analyze(builder: NodeBuilder): void {
        super.analyze(builder)
        this.#inner.build(builder)
      }
      override generate(builder: NodeBuilder): string {
        return this.#inner.build(builder, 'vec4') as string
      }
    }
    const opaque4 = (inner: Node) => nodeObject(new OpaqueNode(inner)) as unknown as Node<'vec4'>
    const assigned = /vUltraTextLocal = (.+);/
    for (const webgl of [false, true]) {
      const plain = generate(
        { motion: false, fill: ({ position, color }) => vec4(color, position.x) },
        { webgl },
      )
      const opaque = generate(
        { motion: false, fill: ({ position, color }) => opaque4(vec4(color, position.x)) },
        { webgl },
      )
      expect(opaque.fragment).toContain('vUltraTextLocal')
      expect(opaque.vertex).toMatch(assigned)
      for (const shader of [plain, opaque]) {
        // It holds the drawn position, the one the vertex stage places.
        const local = assigned.exec(shader.vertex)![1]
        expect(shader.vertex).toContain(`( ${local}, sdfMeta.y )`)
      }

      // An opaque fill that never reads `position` still leaves the varying out.
      const unread = generate(
        { motion: false, fill: ({ uv, color }) => opaque4(vec4(color, uv.x)) },
        { webgl },
      )
      expect(unread.vertex).not.toContain('vUltraTextLocal')
      expect(unread.fragment).not.toContain('vUltraTextLocal')
    }
  })

  it('uses [0, 1] saturate clamps in SdfTextMaterial and TextTone', () => {
    const tone = new TextTone(resolveTextTone({ model: 'outline', backdrop: '#fff' })!)
    const terms = tone.inkTerms(vec3(0.5, 0.25, 0.1))
    const seen = new Set<unknown>()
    const clamps: unknown[] = []
    terms.traverse((node) => {
      if (seen.has(node)) return
      seen.add(node)
      const m = node as {
        method?: string
        bNode?: { value?: unknown }
        cNode?: { value?: unknown }
      }
      if (m.method === 'clamp') clamps.push([m.bNode?.value, m.cNode?.value])
    })
    expect(clamps).toEqual([[0, 1]])

    const shader = generate({
      motion: false,
      fill: ({ uv, color }) => vec4(color, uv.x.add(float(0.1))),
      outline: { width: 1 },
    })
    expect(shader.fragment).toContain('clamp(')
    expect(shader.fragment).toContain('0.0, 1.0 )')
  })

  it('drops discard in TextDecorationMaterial beauty passes while keeping depthWrite, wireframe, and shadow discard', () => {
    vi.stubGlobal('GPUShaderStage', { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 })
    const renderer = readyForShaderGeneration(
      new WebGPURenderer({ canvas: document.createElement('canvas') }),
    )
    vi.spyOn(renderer, 'hasFeature').mockReturnValue(false)
    const geometry = new InstancedBufferGeometry()
    geometry.setAttribute(
      'position',
      new InstancedBufferAttribute(new Float32Array([0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0]), 3),
    )
    geometry.setIndex([0, 1, 2, 0, 2, 3])
    geometry.setAttribute(
      'sdfRect',
      new InstancedBufferAttribute(new Float32Array([0, 0, 10, 10]), 4),
    )
    geometry.setAttribute(
      'decorationRect',
      new InstancedBufferAttribute(new Float32Array([0, 0, 10, 2]), 4),
    )
    geometry.setAttribute('decorationIndex', new InstancedBufferAttribute(new Float32Array([0]), 1))
    geometry.setAttribute(
      'sdfColor',
      new InstancedBufferAttribute(new Uint8Array([255, 255, 255, 255]), 4, true),
    )
    geometry.setAttribute(
      'sdfClip',
      new InstancedBufferAttribute(new Float32Array([0, 0, 20, 20]), 4),
    )
    geometry.setAttribute('sdfMeta', new InstancedBufferAttribute(new Float32Array([0, 0]), 2))
    geometry.instanceCount = 1

    const compile = (material: Material) => {
      const mesh = new Mesh(geometry, material)
      const scene = new Scene()
      scene.add(mesh)
      const builder = new WGSLNodeBuilder(mesh, renderer) as unknown as {
        scene: Scene
        camera: OrthographicCamera
        material: Material
        context: { material: Material }
        build(): void
        fragmentShader: string
      }
      builder.scene = scene
      builder.camera = new OrthographicCamera(0, 20, 20, 0, 0.1, 10)
      builder.material = material
      builder.context.material = material
      builder.build()
      return builder.fragmentShader
    }

    try {
      const beautyMat = new TextDecorationMaterial({ motion: false })
      const beautyFrag = compile(beautyMat)
      expect(beautyFrag).not.toContain('discard')
      expect(beautyFrag).toMatch(/select\( 0\.0, .*, .*vUltraTextLocal\.x >= vUltraTextClip\.x/)
      expect(redeclared(beautyFrag)).toEqual([])

      for (const outputs of [1, 2] as const) {
        const target = drawInto(renderer, outputs)
        const frag = compile(beautyMat)
        if (outputs === 2) expect(frag).toContain('discard;')
        else expect(frag).not.toContain('discard')
        renderer.setRenderTarget(null)
        renderer.setMRT(null)
        target.dispose()
      }

      const depthMat = new TextDecorationMaterial({ motion: false })
      depthMat.depthWrite = true
      expect(compile(depthMat)).toContain('discard;')

      const wireMat = new TextDecorationMaterial({ motion: false })
      wireMat.wireframe = true
      expect(compile(wireMat)).toContain('discard;')

      const shadowMat = new MeshBasicNodeMaterial()
      shadowMat.positionNode = beautyMat.castShadowPositionNode
      shadowMat.maskNode = beautyMat.maskShadowNode
      shadowMat.colorNode = vec4(1)
      expect(compile(shadowMat)).toContain('discard;')

      beautyMat.dispose()
      depthMat.dispose()
      wireMat.dispose()
      shadowMat.dispose()
    } finally {
      geometry.dispose()
      vi.spyOn(renderer, 'setAnimationLoop').mockResolvedValue(undefined)
      void renderer.dispose()
    }
  })

  it('hoists high-quality effect derivatives once in uniform control flow without per-tap duplication', () => {
    for (const opts of [
      { quality: 'high', dropShadow: { offsetX: 2, offsetY: 2 } },
      { quality: 'high', outline: { width: 1 }, dropShadow: { offsetX: 2, offsetY: 2, blur: 1 } },
    ] as Partial<SdfTextMaterialOptions>[]) {
      const { fragment } = generate(opts)
      expect(fragment.match(/\bdpd[xy]\(/g) ?? []).toHaveLength(2)
      expect(fragment.match(/\binverseSqrt\(/g) ?? []).toHaveLength(1)
      // Explicit gradients avoid unstable edge samples on mobile GPUs when an
      // effect clips some of the four taps. The drop shadow uses a second set.
      expect(fragment.match(/textureSampleGrad\(/g)).toHaveLength(8)
      expect(fragment).not.toContain('textureSampleLevel(')
      expect(redeclared(fragment)).toEqual([])
      // Every derivative call must happen before any `if (` conditional branch.
      const firstIf = fragment.indexOf('if (')
      const lastDpd = Math.max(fragment.lastIndexOf('dpdx('), fragment.lastIndexOf('dpdy('))
      expect(lastDpd).toBeGreaterThan(-1)
      if (firstIf !== -1) expect(lastDpd).toBeLessThan(firstIf)
    }
  })

  it('omits sdfClip, vUltraTextClip, vUltraTextLocal, and sdfMeta for unclipped zero-meta static shaders', () => {
    for (const webgl of [false, true]) {
      const staticUnclipped = generate(
        { motion: false },
        { webgl, unclipped: true, zeroMeta: true },
      )
      expect(staticUnclipped.vertex).not.toContain('sdfClip')
      expect(staticUnclipped.vertex).not.toContain('sdfMeta')
      expect(staticUnclipped.vertex).not.toContain('vUltraTextClip')
      expect(staticUnclipped.vertex).not.toContain('vUltraTextLocal')
      expect(staticUnclipped.fragment).not.toContain('vUltraTextClip')
      expect(staticUnclipped.fragment).not.toContain('vUltraTextLocal')
      if (!webgl) {
        expect(redeclared(staticUnclipped.vertex)).toEqual([])
        expect(redeclared(staticUnclipped.fragment)).toEqual([])
      }

      // Animated slide mode and custom vertex still compile cleanly when sdfClip/sdfMeta are absent.
      const animatedFallback = generate({}, { webgl, unclipped: true, zeroMeta: true })
      expect(animatedFallback.vertex).not.toContain('sdfClip')
      expect(animatedFallback.vertex).not.toContain('sdfMeta')
      expect(animatedFallback.vertex).not.toContain('vUltraTextClip')

      const customVertexFallback = generate(
        { motion: false, vertex: ({ position, clip }) => position.add(vec3(clip.x, 0, 0)) },
        { webgl, unclipped: true, zeroMeta: true },
      )
      expect(customVertexFallback.vertex).not.toContain('sdfClip')
      expect(customVertexFallback.vertex).not.toContain('sdfMeta')
    }

    // Constant non-zero z (e.g. z = 1) omits sdfMeta and supplies depth via the lazy UNIFORM_DEPTH uniform.
    vi.stubGlobal('GPUShaderStage', { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 })
    const renderer = readyForShaderGeneration(
      new WebGPURenderer({ canvas: document.createElement('canvas') }),
    )
    renderer.shadowMap.enabled = true
    vi.spyOn(renderer, 'hasFeature').mockReturnValue(false)
    const atlas: SdfAtlas = {
      texture: levelZero(),
      width: 64,
      height: 64,
      pxRange: 12,
      bakeSize: 32,
      mode: 'cpu',
      dispose: () => undefined,
      glyphs: new Map([
        [
          'A',
          {
            key: 'A',
            character: 'A',
            fontKey: 'face',
            u0: 0,
            v0: 0,
            u1: 1,
            v1: 1,
            planeX0: 0,
            planeY0: 0,
            planeX1: 24,
            planeY1: 32,
            descent: 0,
            advance: 24,
          },
        ],
      ]),
    }
    const zOne: DomLayoutSnapshot = {
      width: 64,
      height: 64,
      lineCount: 1,
      atlasSignature: 'A',
      glyphs: [
        {
          glyphKey: 'A',
          fontSize: 32,
          originX: 0,
          lineBottom: 0,
          advance: 24,
          block: 0,
          breakBefore: 'none',
          clip: [0, 0, 64, 64],
          color: [1, 1, 1, 1],
          sequence: 0,
          z: 1,
        },
      ],
      blocks: [],
      rects: [],
      requests: [],
    }
    const { geometry } = createGlyphGeometry(zOne, atlas, 0, undefined, {
      omitUnclipped: true,
      omitZeroMeta: true,
    })
    expect(geometry.getAttribute('sdfMeta')).toBeUndefined()
    expect((geometry as unknown as { [UNIFORM_DEPTH]?: number })[UNIFORM_DEPTH]).toBe(1)
    const material = new SdfTextMaterial({
      atlas: atlas.texture,
      atlasWidth: 64,
      atlasHeight: 64,
      pxRange: 12,
      motion: false,
    })
    const mesh = new Mesh(geometry, material)
    const scene = new Scene()
    scene.add(mesh)
    const builder = new WGSLNodeBuilder(mesh, renderer) as unknown as {
      scene: Scene
      camera: OrthographicCamera
      material: Material
      context: { material: Material }
      build(): void
      vertexShader: string
      updateNodes: {
        isUniformNode?: boolean
        updateType?: string
        value?: unknown
        update?(frame: unknown): void
      }[]
    }
    builder.scene = scene
    builder.camera = new OrthographicCamera(0, 64, 64, 0, 0.1, 100)
    builder.material = material
    builder.context.material = material
    builder.build()
    expect(builder.vertexShader).not.toContain('sdfMeta')
    const depthUniform = builder.updateNodes.find(
      (n) => n.updateType === 'object' && n.isUniformNode,
    )
    expect(depthUniform).toBeDefined()
    depthUniform!.update?.({ object: mesh, camera: builder.camera, scene, renderer })
    expect(depthUniform!.value).toBe(1)
    expect(
      updateGlyphGeometry(
        geometry,
        { ...zOne, glyphs: zOne.glyphs.map((g) => ({ ...g, z: 3 })) },
        atlas,
        0,
      ),
    ).not.toBeNull()
    depthUniform!.update?.({ object: mesh, camera: builder.camera, scene, renderer })
    expect(depthUniform!.value).toBe(3)
    geometry.dispose()
    material.dispose()
    atlas.texture.dispose()
    vi.spyOn(renderer, 'setAnimationLoop').mockResolvedValue(undefined)
    void renderer.dispose()
  })

  it('skips castShadowPositionNode, maskShadowNode, and shadow pass branching when castShadow is false', () => {
    const noShadow = new SdfTextMaterial({
      atlas: levelZero(),
      atlasWidth: 64,
      atlasHeight: 64,
      pxRange: 12,
      motion: false,
      castShadow: false,
    })
    expect(noShadow.castShadowPositionNode).toBeNull()
    expect(noShadow.maskShadowNode).toBeNull()
    const clone = noShadow.clone()
    expect(clone.castShadowPositionNode).toBeNull()
    expect(clone.maskShadowNode).toBeNull()
    noShadow.dispose()
    clone.dispose()

    const noShadowEffects = new SdfTextMaterial({
      atlas: levelZero(),
      atlasWidth: 64,
      atlasHeight: 64,
      pxRange: 12,
      outline: { width: 1 },
      dropShadow: {},
      castShadow: false,
    })
    expect(noShadowEffects.castShadowPositionNode).toBeNull()
    expect(noShadowEffects.maskShadowNode).toBeNull()
    noShadowEffects.dispose()

    const beauty = generate(
      { motion: false, outline: { width: 1 }, dropShadow: {} },
      { castShadow: false },
    )
    expect(redeclared(beauty.fragment)).toEqual([])
  })

  it('streamlines WebGPU static non-shadow beauty shaders with direct WGSL nodes, adaptive trim, and packed uniforms', () => {
    for (const [opts, variant, mode] of [
      [{ motion: false, castShadow: false, tone: false }, {}, 'cov'],
      [
        { motion: false, castShadow: false, tone: { model: 'outline', backdrop: '#fff' } },
        {},
        'toned',
      ],
      [
        { motion: false, castShadow: false, tone: { model: 'macos', backdrop: '#000' } },
        {},
        'dilated',
      ],
      [
        { motion: false, castShadow: false, tone: { model: 'outline' } },
        { unclipped: true, zeroMeta: true },
        'toned',
      ],
    ] as [Partial<SdfTextMaterialOptions>, Variant, 'cov' | 'toned' | 'dilated'][]) {
      const shader = generate(opts, variant)
      expect(redeclared(shader.vertex)).toEqual([])
      expect(redeclared(shader.fragment)).toEqual([])
      for (const stage of [shader.vertex, shader.fragment]) {
        expect((stage.match(/\{/g) ?? []).length).toBe((stage.match(/\}/g) ?? []).length)
      }
      expect(shader.fragment).not.toContain('discard')
      expect(shader.vertex).not.toContain('fn ultra_sdf_')
      expect(shader.fragment).not.toContain('fn ultra_sdf_')
      expect(shader.fragment).toContain('let pr=max(dot(')
      expect(shader.vertex).not.toContain('vUltraTextLocal')
      expect(shader.vertex).not.toContain('vUltraTextClip')
      expect(shader.vertex).toContain('let b=(sdfTrim')
      expect(shader.vertex).toContain('varyings.vUltraSdfUv=uv;')
      expect(shader.vertex).toContain('pow(col.rgb*0.9478672986+0.0521327014,vec3f(2.4))')
      if (variant.unclipped) {
        expect(shader.vertex).not.toContain('let cb=(')
      } else {
        expect(shader.vertex).toContain('let cb=(sdfClip')
      }
      if (mode === 'cov') {
        expect(shader.fragment).not.toContain('var oa=0.0;')
      } else {
        expect(shader.vertex).toContain('1.055*pow(lum,1.0/2.4)-0.055')
        expect(shader.vertex).toContain('varyings.vUltraTextTone=vec3f(dl')
        expect(shader.fragment).toContain('var oa=0.0;')
      }
      if (mode === 'dilated') {
        expect(shader.fragment).toContain('dy*rs')
        expect(shader.fragment).not.toContain('textureSampleGrad(')
      }
    }

    // Fallback to super.setup when wireframe, depthWrite, MRT outputs=2, or WebGL is active.
    for (const fallback of [
      { wireframe: true },
      { depthWrite: true },
      { outputs: 2 as const },
      { webgl: true },
    ]) {
      const shader = generate(
        { motion: false, castShadow: false, tone: { model: 'outline' } },
        fallback,
      )
      expect(shader.fragment).not.toContain('let pr=max(dot(')
      if (fallback.depthWrite || fallback.wireframe || fallback.outputs === 2) {
        expect(shader.fragment).toContain('discard')
      }
    }
  })

  it('streamlines high quality over the mipmapped atlas it is baked with, in a program of its own', () => {
    const base = { motion: false, castShadow: false } as const
    for (const tone of [false, { model: 'outline' }, { model: 'macos' }] as const) {
      const shader = generate({ ...base, tone, quality: 'high' }, { mipmaps: true })
      expect(redeclared(shader.vertex)).toEqual([])
      expect(redeclared(shader.fragment)).toEqual([])
      expect(shader.fragment).toContain('let pr=max(dot(')
      expect(shader.fragment.match(/textureSampleLevel\(/g)).toHaveLength(4)
      expect(shader.fragment).not.toContain('textureSample(')
      // Mip levels blur the field past the support box: whole quads.
      expect(shader.vertex).not.toContain('sdfTrim')
      expect(shader.fragment.includes('dy*rs).x')).toBe(false)
      expect(shader.fragment.includes('const rs=0.0;')).toBe(!tone || tone.model !== 'macos')
    }
    // Without mip levels the quads are trimmed, and with a WebGL backend there is no WGSL.
    for (const variant of [{}, { mipmaps: true, webgl: true }]) {
      expect(generate({ ...base, quality: 'high' }, variant).fragment).not.toContain('let pr=max(')
    }
  })

  it('feeds the shared streamlined program the drawing material and tracks its knobs, tone and depth', () => {
    vi.stubGlobal('GPUShaderStage', { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 })
    const renderer = readyForShaderGeneration(
      new WebGPURenderer({ canvas: document.createElement('canvas') }),
    )
    vi.spyOn(renderer, 'hasFeature').mockReturnValue(false)
    const atlasTex = levelZero()
    const atlas: SdfAtlas = {
      texture: atlasTex,
      width: 64,
      height: 64,
      pxRange: 12,
      bakeSize: 32,
      mode: 'cpu',
      dispose: () => undefined,
      glyphs: new Map([
        [
          'A',
          {
            key: 'A',
            character: 'A',
            fontKey: 'face',
            u0: 0,
            v0: 0,
            u1: 1,
            v1: 1,
            planeX0: 0,
            planeY0: 0,
            planeX1: 24,
            planeY1: 32,
            descent: 0,
            advance: 24,
          },
        ],
      ]),
    }
    const snap: DomLayoutSnapshot = {
      width: 64,
      height: 64,
      lineCount: 1,
      atlasSignature: 'A',
      glyphs: [
        {
          glyphKey: 'A',
          fontSize: 32,
          originX: 0,
          lineBottom: 0,
          advance: 24,
          block: 0,
          breakBefore: 'none',
          clip: [0, 0, 64, 64],
          color: [1, 1, 1, 1],
          sequence: 0,
          z: 0,
        },
      ],
      blocks: [],
      rects: [],
      requests: [],
    }
    const { geometry } = createGlyphGeometry(snap, atlas, 0, undefined, {
      omitUnclipped: true,
      omitZeroMeta: true,
    })
    const mat = new SdfTextMaterial({
      atlas: atlasTex,
      atlasWidth: 64,
      atlasHeight: 64,
      pxRange: 12,
      bakeSize: 32,
      motion: false,
      castShadow: false,
      tone: { model: 'macos', backdrop: '#ffffff' },
    })
    mat.lockUniformDepth(0)
    const mesh = new Mesh(geometry, mat)
    const scene = new Scene()
    scene.add(mesh)
    const builder = new WGSLNodeBuilder(mesh, renderer) as unknown as {
      scene: Scene
      camera: OrthographicCamera
      material: Material
      context: { material: Material }
      build(): void
      updateNodes: {
        updateType?: string
        isUniformNode?: boolean
        isTextureNode?: boolean
        value?: { x?: number; y?: number; z?: number; w?: number }
        update(frame: unknown): void
      }[]
      uniforms: Record<
        'vertex' | 'fragment',
        {
          node: {
            value?: {
              isVector4?: boolean
              isMatrix4?: boolean
              elements?: Float32Array
              x: number
              y: number
              z: number
              w: number
            }
          }
        }[]
      >
      observer: {
        refreshUniforms: readonly string[]
        needsRefresh(ro: unknown, frame: unknown): number | boolean
      }
    }
    builder.scene = scene
    builder.camera = new OrthographicCamera(0, 64, 64, 0, 0.1, 100)
    builder.material = mat
    builder.context.material = mat
    builder.build()

    // Framed + locked depth emits zero per-object or per-render uniform updates for text uniforms.
    const ownObjectUpdates = builder.updateNodes.filter(
      (n) => n.updateType === 'object' && n.isUniformNode && typeof n.value?.w === 'number',
    )
    expect(ownObjectUpdates).toHaveLength(0)

    // Deferred fallback graph remains unmaterialized during streamlined WebGPU setup AND customProgramCacheKey().
    expect(typeof Object.getOwnPropertyDescriptor(mat, 'colorNode')?.get).toBe('function')
    expect(mat.customProgramCacheKey()).toContain('d')
    expect(typeof Object.getOwnPropertyDescriptor(mat, 'colorNode')?.get).toBe('function')

    // One program serves every material of a configuration, and three keeps the nodes of the
    // first one it built. Each object refresh hands them the values of the material that draws.
    const otherAtlas = levelZero()
    const other = new SdfTextMaterial({
      atlas: otherAtlas,
      atlasWidth: 128,
      atlasHeight: 32,
      pxRange: 12,
      bakeSize: 32,
      motion: false,
      castShadow: false,
      tone: { model: 'macos', backdrop: '#ffffff' },
    })
    other.threshold.value = 0.4
    expect(other.customProgramCacheKey()).toBe(mat.customProgramCacheKey())
    const feed = builder.updateNodes.find((n) => n.updateType === 'object' && n.isTextureNode)!
    const packed = (stage: 'vertex' | 'fragment', pick: (v: { x: number; w: number }) => boolean) =>
      builder.uniforms[stage].map((u) => u.node.value).find((v) => v?.isVector4 && pick(v))!
    const params = packed('fragment', (v) => v.w === 0.5)
    const trim = packed('vertex', (v) => v.x === 64)
    const frameRenderer = { alpha: false, getClearAlpha: () => 1, getRenderTarget: () => null }
    builder.camera.position.set(10, 20, 50)
    builder.camera.updateMatrixWorld()
    builder.camera.updateProjectionMatrix()
    mesh.position.set(3, -5, 2)
    mesh.updateMatrixWorld()
    feed.update({
      material: other,
      object: mesh,
      camera: builder.camera,
      renderer: frameRenderer,
      scene,
    })
    expect(feed.value).toBe(otherAtlas)
    expect(params.w).toBe(0.4)
    expect([params.x, params.y]).toEqual([
      other.unitRange.value.x * 0.5,
      other.unitRange.value.y * 0.5,
    ])
    expect([trim.x, trim.y]).toEqual([128, 32])
    const mvpNode = builder.uniforms.vertex.map((u) => u.node.value).find((v) => v?.isMatrix4)!
    const expectedMvp = builder.camera.projectionMatrix
      .clone()
      .multiply(builder.camera.matrixWorldInverse)
      .multiply(mesh.matrixWorld)
    expect(Array.from(mvpNode.elements!)).toEqual(Array.from(expectedMvp.elements))

    // Streamlined observer restricts material diffing and forces refresh on camera matrix changes.
    expect(builder.observer.refreshUniforms).toEqual(['shininess', 'opacity'])
    const fakeTarget = {}
    const fakeRo = {
      object: mesh,
      material: mat,
      geometry,
      camera: builder.camera,
      scene,
      bundle: null,
      context: { width: 64, height: 64 },
      lightsNode: { getBuiltinLights: () => [] },
      _geometries: { attributes: { disposeVersion: 0, has: () => true } },
      getVertexBuffers: () => [],
      getIndex: () => null,
      renderer: {
        getRenderTarget: () => null,
        getOutputRenderTarget: () => fakeTarget,
        getCanvasTarget: () => fakeTarget,
        getMRT: () => null,
      },
    }
    expect(
      builder.observer.needsRefresh(fakeRo, {
        renderId: 1,
        camera: builder.camera,
        renderer: fakeRo.renderer,
      }),
    ).toBe(2)
    feed.update({
      material: mat,
      object: mesh,
      camera: builder.camera,
      renderer: frameRenderer,
      scene,
    })
    expect(feed.value).toBe(atlasTex)
    expect(params.w).toBe(0.5)
    expect([trim.x, trim.y]).toEqual([64, 64])
    // Second frame with no changes stays at SHARED (no spurious FULL from first attach).
    expect(
      builder.observer.needsRefresh(fakeRo, {
        renderId: 2,
        camera: builder.camera,
        renderer: fakeRo.renderer,
      }),
    ).toBe(1)
    // Moving the camera forces a FULL refresh so CPU-precomputed MVP uploads.
    builder.camera.position.set(12, 20, 50)
    builder.camera.updateMatrixWorld()
    expect(
      builder.observer.needsRefresh(fakeRo, {
        renderId: 3,
        camera: builder.camera,
        renderer: fakeRo.renderer,
      }),
    ).toBe(2)

    // Without graph nodes three writes an object's uniforms only when it sees a change: the
    // material's revision, read as a property three watches, moves with every value it feeds.
    const revision = (m: SdfTextMaterial): number =>
      (m as unknown as { shininess: number }).shininess
    let seen = revision(mat)
    expect(revision(mat)).toBe(seen)
    atlasTex.needsUpdate = true
    expect(revision(mat)).toBeGreaterThan(seen)
    seen = revision(mat)
    mat.threshold.value = 0.55
    expect(revision(mat)).toBeGreaterThan(seen)
    seen = revision(mat)
    mat.stemDarkening.value = 0.25
    expect(revision(mat)).toBeGreaterThan(seen)
    seen = revision(mat)
    expect(mat.setTone(resolveTextTone({ model: 'macos', backdrop: '#000000' }))).toBe(true)
    expect(revision(mat)).toBeGreaterThan(seen)
    seen = revision(mat)
    mat.lockUniformDepth(2.5)
    expect(revision(mat)).toBeGreaterThan(seen)
    seen = revision(mat)
    expect(revision(mat)).toBe(seen)
    expect(revision(other)).toBe(revision(other))
    feed.update({ material: mat, object: mesh, renderer: frameRenderer, scene })
    expect(params.w).toBe(0.55)
    expect(params.z).toBe(0.25)
    expect(mat.threshold.value).toBe(0.55)
    expect(mat.stemDarkening.value).toBe(0.25)
    other.dispose()
    otherAtlas.dispose()

    // Reading a deferred node materializes fallback nodes lazily on demand.
    expect(mat.colorNode).toBeTruthy()
    expect(mat.positionNode).toBeTruthy()
    expect(typeof Object.getOwnPropertyDescriptor(mat, 'colorNode')?.get).toBe('undefined')

    geometry.dispose()
    mat.dispose()
    atlasTex.dispose()
    vi.spyOn(renderer, 'setAnimationLoop').mockResolvedValue(undefined)
    void renderer.dispose()
  })

  it('streamlines batched static beauty shaders even with default castShadow while keeping shadow passes', () => {
    const beauty = generate(
      { motion: false, tone: false },
      { batched: true, unclipped: true, zeroMeta: true },
    )
    expect(redeclared(beauty.vertex)).toEqual([])
    expect(redeclared(beauty.fragment)).toEqual([])
    expect(beauty.vertex).toContain('sdfGroupTransforms.value[sl]')
    expect(beauty.vertex).toContain('let b=(sdfTrim')
    expect(beauty.vertex).toContain('let cx=(m0*(1.0-yy-zz)')
    expect(beauty.fragment).toContain('let pr=max(dot(')
    expect(beauty.fragment).not.toContain('discard')

    const tonedBatched = generate(
      { motion: false, tone: { model: 'macos', backdrop: '#fff' } },
      { batched: true, unclipped: true, zeroMeta: true },
    )
    expect(redeclared(tonedBatched.vertex)).toEqual([])
    expect(redeclared(tonedBatched.fragment)).toEqual([])
    expect(tonedBatched.vertex).toContain('sdfGroupTransforms.value[sl]')
    expect(tonedBatched.fragment).toContain('dy*rs')
    expect(tonedBatched.fragment).not.toContain('textureSampleGrad(')
    expect(tonedBatched.fragment).toContain('var oa=0.0;')

    const batchedShadow = generate(
      { motion: false, tone: false },
      { batched: true, shadow: 'pass', unclipped: true, zeroMeta: true },
    )
    expect(batchedShadow.fragment).not.toContain('let pr=max(dot(')
    expect(batchedShadow.fragment).toContain('discard')

    // Unbatched static material with default castShadow: true keeps super.setup()
    const unbatchedCastShadow = generate(
      { motion: false, tone: false },
      { unclipped: true, zeroMeta: true },
    )
    expect(unbatchedCastShadow.fragment).not.toContain('let pr=max(dot(')
  })

  it('streamlines WebGPU animated beauty shaders across motion modes and tracks setMotion() via shininess', () => {
    for (const [opts, variant] of [
      [{ motion: { mode: 'offset' }, castShadow: false, tone: false }, {}],
      [
        {
          motion: { mode: 'scale' },
          castShadow: false,
          tone: { model: 'macos', backdrop: '#000' },
        },
        {},
      ],
      [{ motion: { mode: 'opacity' }, castShadow: false, textShaping: 'browser' }, {}],
      [
        { motion: { mode: 'all' }, tone: false },
        { batched: true, unclipped: true, zeroMeta: true },
      ],
    ] as [Partial<SdfTextMaterialOptions>, Variant][]) {
      const shader = generate(opts, variant)
      expect(redeclared(shader.vertex)).toEqual([])
      expect(redeclared(shader.fragment)).toEqual([])
      for (const stage of [shader.vertex, shader.fragment]) {
        expect((stage.match(/\{/g) ?? []).length).toBe((stage.match(/\}/g) ?? []).length)
      }
      expect(shader.fragment).toContain('let pr=max(dot(')
      expect(shader.fragment).not.toContain('discard')
      expect(shader.vertex).toContain('let pu=sin(')
      expect(shader.vertex).not.toContain('vUltraTextLocal')
      expect(shader.vertex).not.toContain('vUltraTextClip')
      expect(shader.fragment).not.toContain('vUltraTextLocal')
      expect(shader.fragment).not.toContain('inClip')
      if (variant.unclipped) {
        expect(shader.vertex).not.toContain('sdfClip')
      } else {
        expect(shader.vertex).toContain('let cb=(sdfClip-p0.xyxy)')
      }
      if (opts.textShaping === 'browser') {
        expect(shader.vertex).toContain('sdfRunMotion')
      }
    }

    vi.stubGlobal('GPUShaderStage', { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 })
    const renderer = readyForShaderGeneration(
      new WebGPURenderer({ canvas: document.createElement('canvas') }),
    )
    vi.spyOn(renderer, 'hasFeature').mockReturnValue(false)
    const atlasTex = levelZero()
    const atlas: SdfAtlas = {
      texture: atlasTex,
      width: 64,
      height: 64,
      pxRange: 12,
      bakeSize: 32,
      mode: 'cpu',
      dispose: () => undefined,
      glyphs: new Map([
        [
          'A',
          {
            key: 'A',
            character: 'A',
            fontKey: 'face',
            u0: 0,
            v0: 0,
            u1: 1,
            v1: 1,
            planeX0: 0,
            planeY0: 0,
            planeX1: 24,
            planeY1: 32,
            descent: 0,
            advance: 24,
          },
        ],
      ]),
    }
    const snap: DomLayoutSnapshot = {
      width: 64,
      height: 64,
      lineCount: 1,
      atlasSignature: 'A',
      glyphs: [
        {
          glyphKey: 'A',
          fontSize: 32,
          originX: 0,
          lineBottom: 0,
          advance: 24,
          block: 0,
          breakBefore: 'none',
          clip: [0, 0, 64, 64],
          color: [1, 1, 1, 1],
          sequence: 0,
          z: 0,
        },
      ],
      blocks: [],
      rects: [],
      requests: [],
    }
    const { geometry } = createGlyphGeometry(snap, atlas, 0)
    const mat = new SdfTextMaterial({
      atlas: atlasTex,
      atlasWidth: 64,
      atlasHeight: 64,
      pxRange: 12,
      bakeSize: 32,
      motion: { mode: 'offset' },
      castShadow: false,
      tone: false,
    })
    const mesh = new Mesh(geometry, mat)
    const scene = new Scene()
    scene.add(mesh)
    const builder = new WGSLNodeBuilder(mesh, renderer) as unknown as {
      scene: Scene
      camera: OrthographicCamera
      material: Material
      context: { material: Material }
      build(): void
      updateNodes: {
        updateType?: string
        isTextureNode?: boolean
        update(frame: unknown): void
      }[]
      uniforms: Record<
        'vertex',
        { node: { value?: { isVector4?: boolean; x: number; y: number; z: number; w: number } } }[]
      >
    }
    builder.scene = scene
    builder.camera = new OrthographicCamera(0, 64, 64, 0, 0.1, 100)
    builder.material = mat
    builder.context.material = mat
    builder.build()

    expect(typeof Object.getOwnPropertyDescriptor(mat, 'colorNode')?.get).toBe('function')
    const feed = builder.updateNodes.find((n) => n.updateType === 'object' && n.isTextureNode)!
    const frameRenderer = { alpha: false, getClearAlpha: () => 1, getRenderTarget: () => null }
    feed.update({ material: mat, object: mesh, renderer: frameRenderer, scene })
    const revision = (m: SdfTextMaterial): number =>
      (m as unknown as { shininess: number }).shininess
    let seen = revision(mat)
    mat.setMotion({ mode: 'scale', strength: 24, speed: 2, stagger: 0.1 })
    expect(revision(mat)).toBeGreaterThan(seen)
    seen = revision(mat)
    expect(revision(mat)).toBe(seen)
    feed.update({ material: mat, object: mesh, renderer: frameRenderer, scene })
    const vm0 = builder.uniforms.vertex
      .map((u) => u.node.value)
      .find((v) => v?.isVector4 && v.x === 2 && v.y === 24 && v.z === 2 && v.w === 0.1)
    expect(vm0).toBeDefined()

    geometry.dispose()
    mat.dispose()
    atlasTex.dispose()
    vi.spyOn(renderer, 'setAnimationLoop').mockResolvedValue(undefined)
    void renderer.dispose()
  })

  it('omits vUltraFillUv via ReadVaryingWriteNode when a custom fill never reads uv', () => {
    for (const webgl of [false, true]) {
      const noUv = generate(
        { fill: ({ color }) => vec4(color.mul(0.5), 1), tone: false },
        { webgl, shadow: false, untrimmed: true },
      )
      expect(noUv.vertex).not.toContain('vUltraFillUv')
      expect(noUv.fragment).not.toContain('vUltraFillUv')

      const noUvShadow = generate(
        { fill: ({ color }) => vec4(color.mul(0.5), 1), tone: false },
        { webgl, shadow: true, untrimmed: true },
      )
      expect(noUvShadow.vertex).not.toContain('vUltraFillUv')
      expect(noUvShadow.fragment).not.toContain('vUltraFillUv')

      const withUvBeauty = generate(
        { fill: ({ uv, color }) => vec4(color.mul(uv.x), 1), tone: false },
        { webgl, shadow: false, untrimmed: true },
      )
      expect(withUvBeauty.vertex).toContain('vUltraFillUv')
      expect(withUvBeauty.fragment).toContain('vUltraFillUv')
    }
  })

  it('folds ink alpha into toned whole-SDF effects to match analytic text over an underlay', () => {
    const tone = { model: 'windows' as const, backdrop: 1 }
    const whole = generate(
      { outline: { width: 1 }, dropShadow: { offsetX: 2, offsetY: -2 }, tone, motion: false },
      { webgl: false, shadow: false, untrimmed: true },
    )
    const underlay = generate(
      {
        outline: { width: 1 },
        dropShadow: { offsetX: 2, offsetY: -2 },
        tone,
        motion: false,
        underlay: true,
      },
      { webgl: false, shadow: false, untrimmed: true },
    )
    const untoned = generate(
      {
        outline: { width: 1 },
        dropShadow: { offsetX: 2, offsetY: -2 },
        tone: false,
        motion: false,
      },
      { webgl: false, shadow: false, untrimmed: true },
    )
    // Folded whole-SDF effects evaluate the tone polynomial with ink alpha (`vUltraTextColor.w`)
    // and clamp `min(1, alpha * vUltraTextColor.w)` just like plain toned SDF / Slug + underlay.
    expect(whole.fragment).toContain('vUltraTextTone')
    expect(whole.fragment).toMatch(/vUltraTextTone\.x \* \( \w+ \* vUltraTextColor\.w \)/)
    expect(whole.fragment).toMatch(/min\( 1\.0, \( \w+\.w \* vUltraTextColor\.w \) \)/)
    expect(underlay.fragment).toMatch(/vUltraTextTone\.x \* \( \w+ \* vUltraTextColor\.w \)/)
    expect(untoned.fragment).not.toContain('vUltraTextTone')
    expect(untoned.fragment).not.toMatch(/min\( 1\.0, \( \w+\.w \* vUltraTextColor\.w \) \)/)
    expect(redeclared(whole.fragment)).toEqual([])
  })
})
