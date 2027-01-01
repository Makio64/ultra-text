import {
  Color,
  ColorManagement,
  LinearFilter,
  LinearSRGBColorSpace,
  Matrix4,
  NearestFilter,
  Node,
  Vector2,
  Vector4,
  type ColorRepresentation,
  type NodeBuilder,
  type StorageBufferNode,
  type Texture,
  type UniformNode,
} from 'three/webgpu'
import {
  attribute,
  clamp,
  dFdx,
  dFdy,
  dot,
  float,
  getCurrentStack,
  instanceIndex,
  max,
  min,
  mix,
  positionGeometry,
  saturate,
  setCurrentStack,
  stack,
  step,
  smoothstep,
  texture,
  time,
  uniform,
  varying,
  varyingProperty,
  vec2,
  vec3,
  vec4,
  viewportSize,
} from 'three/tsl'

import type {
  SdfColorLayer,
  SdfDropShadowOptions,
  SdfMotionOptions,
  SdfOutlineOptions,
  SdfTextQuality,
} from '../types.js'
import { atlasField, atlasVersion, fieldSource } from '../atlas/atlasField.js'
import { attributeStorage } from './storageNode.js'
import { UNIFORM_DEPTH } from './geometryUtils.js'
import {
  blendsWithoutDiscard,
  createGroupTransformsNode,
  GlyphTextMaterial,
  isBatchedGlyphGeometry,
  lazy,
  runBeautyClipDiffuseColor,
  type GlyphPaintExtension,
  type GlyphTextMaterialOptions,
  type GlyphVertexExtension,
} from './GlyphTextMaterial.js'
import type { ToneFrameRenderer, ToneFrameScene } from './tone.js'

// Effect composition and atlas-cell clamping adapted from pmndrs/glyph (MIT).
// Copyright (c) 2026 Poimandres. See THIRD_PARTY_NOTICES.md and licenses/GLYPH-MIT.txt.

export interface SdfTextMaterialOptions extends GlyphTextMaterialOptions {
  /** Companion colour band from SdfAtlas; omitted keeps the original shader graph. */
  colorLayer?: SdfColorLayer
  outline?: SdfOutlineOptions | undefined
  dropShadow?: SdfDropShadowOptions | undefined
  /** The single-channel distance-field texture, from `SdfAtlas.texture`. */
  atlas: Texture
  /** Atlas width in texels, from `SdfAtlas.width`. */
  atlasWidth: number
  /** Atlas height in texels, from `SdfAtlas.height`. */
  atlasHeight: number
  /** Distance-field pixel range, from `SdfAtlas.pxRange`. */
  pxRange: number
  /** Font size of the atlas bake in texels, from `SdfAtlas.bakeSize`. Defaults to `96`. */
  bakeSize?: number
  /**
   * First texel row of the atlas's monochrome shapes, from `SdfAtlas.shapeTop`: glyphs from
   * that row down keep their baked coverage where text takes a tone. Defaults to none.
   */
  shapeTop?: number | undefined
  /**
   * SDF contour in the atlas encoding. Defaults to `0.5`, the baked outline; colour glyphs
   * then keep `0.515`, which hides the faint shading around some emoji strikes.
   */
  threshold?: number
  /** Coverage required by the shadow silhouette. Defaults to `0.5`. */
  shadowCutoff?: number
  /** `'high'` averages four samples per pixel. Defaults to `'standard'`. */
  quality?: SdfTextQuality
  /** Extra weight in screen pixels for glyphs under 16 pixels per em. Defaults to `0`. */
  stemDarkening?: number
  /**
   * @internal Draws the outline ring and drop shadow alone, under analytic text drawn after
   * it with the same coverage: the underlay of the Windfoil and Slug backends. Needs an
   * outline or a drop shadow.
   */
  underlay?: boolean
}

type GlyphGeometry = {
  hasAttribute(name: string): boolean
  attributes?: Record<string, unknown>
  morphAttributes?: { position?: unknown; normal?: unknown; color?: unknown }
  [UNIFORM_DEPTH]?: number
} | null

const getStreamAttrs = lazy(() => ({
  rect: attribute<'vec4'>('sdfRect', 'vec4'),
  uvRect: attribute<'vec4'>('sdfUvRect', 'vec4'),
  color: attribute<'vec4'>('sdfColor', 'vec4'),
  trim: attribute<'vec4'>('sdfTrim', 'vec4'),
  clip: attribute<'vec4'>('sdfClip', 'vec4'),
  meta: attribute<'vec2'>('sdfMeta', 'vec2'),
  runMotion: attribute<'vec3'>('sdfRunMotion', 'vec3'),
  groupIndex: attribute<'uint'>('sdfGroupIndex', 'uint'),
}))

/** What the streamlined graph calls on three's builder. */
const BUILDER_FNS = [
  'addStack',
  'removeStack',
  'addFlow',
  'getNodeProperties',
  'getVaryingFromNode',
  'getPropertyName',
  'addLineFlowCode',
] as const

const VARY_SPECS = [
  [{ isGlobal: () => false }, 'vUltraSdfUv', 'vec2', false],
  [{ isGlobal: () => false }, 'vUltraTextColor', 'vec4', true],
  [{ isGlobal: () => false }, 'vUltraTextTone', 'vec3', true],
] as const

const vary = (b: StreamBuilder, index: 0 | 1 | 2, stage?: string): string => {
  const [key, name, type, flat] = VARY_SPECS[index]
  const v = b.getVaryingFromNode(key, name, type, flat ? 'flat' : null, flat ? 'either' : null)
  v.needsInterpolation ||= b.shaderStage === 'fragment'
  return stage ? b.getPropertyName(v, stage) : ''
}

interface StreamNodeProps {
  a?: Node
  c?: Node
  d?: Node
  e?: Node
  f?: Node
  g?: Node
  h?: Node
  i?: Node
  j?: Node
  k?: Node
  l?: Node
  m?: Node
  n?: Node
  o?: Node
  p?: Node
  q?: Node
  r?: Node
  s?: Node
  t?: Node
  u?: Node
  v?: Node
  w?: Node
  x?: Node
}

interface StreamBuilder {
  shaderStage: string
  getNodeProperties(node: Node): StreamNodeProps
  getVaryingFromNode(
    node: object,
    name: string,
    type: string,
    interpolationType?: string | null,
    interpolationSampling?: string | null,
  ): { needsInterpolation: boolean }
  getPropertyName(node: object, shaderStage?: string): string
  addLineFlowCode(code: string, node?: Node): void
}

const snip = (node: Node, builder: NodeBuilder, output?: string): string =>
  (node as { build(b: NodeBuilder, out?: string): string }).build(builder, output)

const LAZY_NODE_KEYS = [
  'positionNode',
  'castShadowPositionNode',
  'colorNode',
  'maskNode',
  'maskShadowNode',
] as const

const setupStreamVaryings = (b: StreamBuilder, hasTone: boolean): void => {
  vary(b, 0)
  vary(b, 1)
  if (hasTone) vary(b, 2)
}

const STREAM_REFRESH_UNIFORMS = ['shininess', 'opacity'] as const

interface StreamCamLike {
  readonly projectionMatrix?: Matrix4
  readonly matrixWorldInverse?: Matrix4
}

interface StreamObserverLike {
  refreshUniforms: readonly string[]
  renderId?: unknown
  needsRefresh(
    ro: { readonly camera?: StreamCamLike },
    frame?: { readonly camera?: StreamCamLike },
  ): number | boolean
}

// Metal compiles the small-atlas program faster when its projection is four columns.
type Column = UniformNode<'vec4', Vector4>
type Projection = UniformNode<'mat4', Matrix4> | readonly [Column, Column, Column, Column]
const projection = /* @__PURE__ */ new Matrix4()

class SdfStreamVertexNode extends Node {
  static readonly type = 'UltraSdfStreamVertexNode'
  readonly #f: number
  readonly #mvp: Projection
  readonly #d: UniformNode<'float', number> | null
  readonly #vt: UniformNode<'vec4', Vector4> | null
  readonly #tr: UniformNode<'vec4', Vector4> | null
  readonly #dl: UniformNode<'vec4', Vector4> | null
  readonly #m0: UniformNode<'vec4', Vector4> | null
  readonly #gp: StorageBufferNode<'vec4'> | null

  constructor(
    flags: number,
    mvpUniform: Projection,
    depthUniform: UniformNode<'float', number> | null,
    vertTone: UniformNode<'vec4', Vector4> | null,
    vertTrim: UniformNode<'vec4', Vector4> | null,
    fragDilation: UniformNode<'vec4', Vector4> | null,
    vertMotion0: UniformNode<'vec4', Vector4> | null,
    groupNode: StorageBufferNode<'vec4'> | null,
  ) {
    super('vec4')
    this.#f = flags
    this.#mvp = mvpUniform
    this.#d = depthUniform
    this.#vt = vertTone
    this.#tr = vertTrim
    this.#dl = fragDilation
    this.#m0 = vertMotion0
    this.#gp = groupNode
  }

  override getNodeType(): string {
    return 'vec4'
  }

  override setup(builder: NodeBuilder): null {
    const b = builder as unknown as StreamBuilder
    const p = b.getNodeProperties(this)
    const f = this.#f
    const attrs = getStreamAttrs()
    if ('value' in this.#mvp) p.a = this.#mvp
    else [p.a, p.v, p.w, p.x] = this.#mvp
    p.c = positionGeometry
    p.d = attrs.rect
    p.e = attrs.uvRect
    p.f = attrs.color
    if (f & 2) {
      p.g = attrs.trim
      p.h = viewportSize
      p.i = this.#tr!
      if (this.#dl) p.j = this.#dl
    }
    if (f & 4) p.k = attrs.clip
    if (f & 8) p.l = attrs.meta
    if (this.#d) p.m = this.#d
    if (this.#vt) p.n = this.#vt
    if (f & 64) p.r = attrs.runMotion
    if (f & 32) {
      p.o = time
      p.p = this.#m0!
      if (!(f & 64)) p.s = float(instanceIndex)
    }
    if (f & 16) {
      p.t = attrs.groupIndex
      p.u = this.#gp!
    }
    setupStreamVaryings(b, !!(f & 1))
    return null
  }

  override generate(builder: NodeBuilder): string {
    const b = builder as unknown as StreamBuilder
    const p = b.getNodeProperties(this)
    const f = this.#f
    const sn = (n: Node | undefined, o?: string) => (n ? snip(n, builder, o) : '')
    const mvp = p.v
      ? `let m0=${sn(p.a)};let m1=${sn(p.v)};let m2=${sn(p.w)};let m3=${sn(p.x)};`
      : `let m=${sn(p.a, 'mat4')};`
    const q = sn(p.c, 'vec3')
    const r = sn(p.d, 'vec4')
    const u = sn(p.e, 'vec4')
    const c = sn(p.f, 'vec4')
    const toneExpr = sn(p.n, 'vec4')
    const metaExpr = sn(p.l, 'vec2')
    const z = metaExpr ? `${metaExpr}.y` : p.n ? `${toneExpr}.w` : sn(p.m, 'float')
    const uvProp = vary(b, 0, 'vertex')
    const colProp = vary(b, 1, 'vertex')
    let code = `let q=${q}.xy;let r=${r};let u=${u};${mvp}`
    let useCols = !(f & 16)
    if (!(f & 16)) {
      code += p.v
        ? `let cx=m0;let cy=m1;let cz=m2*${z}+m3;`
        : `let cx=m[0u];let cy=m[1u];let cz=m[2u]*${z}+m[3u];`
    } else {
      const gIdx = sn(p.t, 'uint')
      const group = sn(p.u)
      code += `let sl=${gIdx}*2u;let gp=${group}[sl];let gr=${group}[sl+1u];`
      if (f & 2) {
        useCols = true
        code +=
          (p.v ? '' : 'let m0=m[0u];let m1=m[1u];let m2=m[2u];let m3=m[3u];') +
          'let s=gp.w;' +
          `let q2=gr.xyz+gr.xyz;let xx=gr.x*q2.x;let yy=gr.y*q2.y;let zz=gr.z*q2.z;` +
          `let xy=gr.x*q2.y;let xz=gr.x*q2.z;let yz=gr.y*q2.z;` +
          `let wx=gr.w*q2.x;let wy=gr.w*q2.y;let wz=gr.w*q2.z;` +
          `let cx=(m0*(1.0-yy-zz)+m1*(xy+wz)+m2*(xz-wy))*s;` +
          `let cy=(m0*(xy-wz)+m1*(1.0-xx-zz)+m2*(yz+wx))*s;` +
          `let rz=vec3f(xz+wy,yz-wx,1.0-xx-yy)*(s*${z})+gp.xyz;` +
          `let cz=m0*rz.x+m1*rz.y+m2*rz.z+m3;`
      }
    }
    const clipExpr = sn(p.k, 'vec4')
    if (f & 32) {
      const vm0 = sn(p.p, 'vec4')
      const tm = sn(p.o, 'float')
      const ctr =
        f & 64
          ? `let rm=${sn(p.r, 'vec3')};let ce=rm.xy;let gi=rm.z;`
          : `let ce=(r.xy+r.zw)*0.5;let gi=${sn(p.s, 'float')};`
      code +=
        `${ctr}let vm0=${vm0};let mm=i32(vm0.x);` +
        `var es=1.0;var ad=vec2f(0.0);var ma=1.0;` +
        `if(mm!=0){let ck=${tm}*vm0.z;if(mm==3){` +
        `ad=vec2f(sin(ck*3.1+gi*0.55)*vm0.y*0.32,cos(ck*2.7+gi*0.45)*vm0.y*0.18);` +
        `}else{let pu=sin((ck-gi*vm0.w)*6.2831853)*0.5+0.5;` +
        `es=select(select(1.0,0.94+pu*0.08,mm==8),0.86+pu*0.22,mm==2);` +
        `ma=select(select(1.0,0.55+pu*0.45,mm==8),0.25+pu*0.75,mm==1);` +
        `if(mm==8){ad.y=sin(ck*2.5+gi*0.35)*vm0.y*0.16;}}}`
    }
    code += `let us=u.zw-u.xy;let rs=r.zw-r.xy;`
    if (f & 32) code += `let p0=ce+(r.xy-ce)*es+ad;let ps=rs*es;`
    const pOrigin = f & 32 ? 'p0' : 'r.xy'
    const pSpan = f & 32 ? 'ps' : 'rs'
    const hasLoHi = !!(f & 6)
    if (f & 2) {
      const trim = sn(p.g, 'vec4')
      const vp = sn(p.h, 'vec2')
      const vt = sn(p.i, 'vec4')
      const vdExpr = sn(p.j, 'vec4')
      code +=
        `let ius=1.0/us;let b=(${trim}-u.xyxy)*vec4f(ius,ius);` +
        `let sum=abs((b.xy+b.zw)-vec2f(1.0));var lo=vec2f(0.0);var hi=vec2f(1.0);` +
        `if(max(sum.x,sum.y)<1.0){lo=saturate(b.xy);hi=saturate(b.zw);let ti=${vt};` +
        `if(ti.z>0.0){let pos=${pOrigin}+${pSpan}*q;let cp=cx*pos.x+cy*pos.y+cz;` +
        `if(cp.w>1e-4){let iw=1.0/cp.w;let ihs=iw*(${vp}*0.5);let jx=(cx.xy-cp.xy*(cx.w*iw))*ihs;let jy=(cy.xy-cp.xy*(cy.w*iw))*ihs;` +
        `let itx=1.0/max(abs(us)*ti.xy,vec2f(1e-4));let rx=${pSpan}*itx;let sc2=min(dot(jx,jx)*(rx.x*rx.x),dot(jy,jy)*(rx.y*rx.y));` +
        `if(sc2>1e-8){let isc=inverseSqrt(sc2);var tr=fma(ti.w,isc,0.58);` +
        (vdExpr
          ? `let di=${vdExpr};if(di.z>0.0&&di.w<di.z*isc){tr+=2.0*min(di.x*di.w,di.y*isc);}`
          : '') +
        `if(tr<ti.z){let ht=0.5*itx;` +
        `let d=min(vec2f(ti.z-tr)*itx,max((hi-lo)*0.5-ht,vec2f(0.0)));` +
        `lo=min(select(lo,lo+d,b.xy>ht),hi);hi=max(select(hi,hi-d,b.zw<vec2f(1.0)-ht),lo);}}}}}`
      if (f & 4) {
        code +=
          `let cb=(${clipExpr}-${pOrigin}.xyxy)/max(${pSpan},vec2f(1e-6)).xyxy;` +
          `lo=saturate(max(lo,cb.xy));hi=max(lo,saturate(min(hi,cb.zw)));`
      }
    } else if (f & 4) {
      code +=
        `let cb=(${clipExpr}-${pOrigin}.xyxy)/max(${pSpan},vec2f(1e-6)).xyxy;` +
        `let lo=saturate(cb.xy);let hi=max(lo,saturate(cb.zw));`
    }
    const qt = hasLoHi ? 'mix(lo,hi,q)' : 'q'
    code +=
      `let qt=${qt};let px=${pOrigin}+${pSpan}*qt;let uv=u.xy+us*qt;` +
      `${uvProp}=uv;let col=${c};` +
      `let lin=select(pow(col.rgb*0.9478672986+0.0521327014,vec3f(2.4)),col.rgb*0.0773993808,col.rgb<=vec3f(0.04045));` +
      `${colProp}=vec4f(lin,col.a${f & 32 ? '*ma' : ''});`
    if (f & 1) {
      const toneProp = vary(b, 2, 'vertex')
      code +=
        `let ink=${toneExpr}.xyz;let lum=saturate(dot(lin,vec3f(0.2126,0.7152,0.0722)));` +
        `let lm=select(1.055*pow(lum,1.0/2.4)-0.055,lum*12.92,lum<=0.0031308);` +
        `let dl=lm-ink.x;let k=ink.x*(3.0*0.305306011)+0.682171111;` +
        `let slv=ink.x*(k+0.682171111)+0.012522878+dl*(k+dl*0.305306011);` +
        `${toneProp}=vec3f(dl,ink.y/slv,ink.z*min(floor(lm*4.0),3.0));`
    }
    if (useCols) {
      code += `let clip=cx*px.x+cy*px.y+cz;`
    } else {
      code +=
        `let bp=vec3f(px,${z})*gp.w;let bt=cross(gr.xyz,bp)*2.0;` +
        `let bpl=bp+gr.w*bt+cross(gr.xyz,bt)+gp.xyz;` +
        (p.v ? 'let clip=m0*bpl.x+m1*bpl.y+m2*bpl.z+m3;' : 'let clip=m*vec4f(bpl,1.0);')
    }
    b.addLineFlowCode(code + '\n', this)
    return 'clip'
  }
}

class SdfStreamFragmentNode extends Node {
  static readonly type = 'UltraSdfStreamFragmentNode'
  readonly #tx: Node
  readonly #pm: UniformNode<'vec4', Vector4>
  readonly #cv: UniformNode<'vec4', Vector4>
  readonly #dl: UniformNode<'vec4', Vector4> | null
  readonly #t: boolean
  readonly #h: UniformNode<'vec4', Vector4> | null
  readonly #size: Column | null
  readonly #stride: UniformNode<'uint', number> | null

  constructor(
    texNode: Node,
    params: UniformNode<'vec4', Vector4>,
    curve: UniformNode<'vec4', Vector4>,
    dilation: UniformNode<'vec4', Vector4> | null,
    hasTone: boolean,
    high: UniformNode<'vec4', Vector4> | null,
    size: Column | null,
    stride: UniformNode<'uint', number> | null,
  ) {
    super('vec4')
    this.#h = high
    this.#size = size
    this.#stride = stride
    this.#tx = texNode
    this.#pm = params
    this.#cv = curve
    this.#dl = dilation
    this.#t = hasTone
  }

  override getNodeType(): string {
    return 'vec4'
  }

  override setup(builder: NodeBuilder): null {
    const b = builder as unknown as StreamBuilder
    const p = b.getNodeProperties(this)
    p.a = this.#tx
    p.c = this.#pm
    p.d = this.#cv
    if (this.#dl) p.e = this.#dl
    if (this.#h) p.f = this.#h
    if (this.#size) p.g = this.#size
    if (this.#stride) p.h = this.#stride
    setupStreamVaryings(b, this.#t)
    return null
  }

  override generate(builder: NodeBuilder): string {
    const b = builder as unknown as StreamBuilder
    const p = b.getNodeProperties(this)
    const hasTone = this.#t
    const sn = (n: Node | undefined, o?: string) => (n ? snip(n, builder, o) : '')
    const tex = sn(p.a, p.g ? undefined : 'texture')
    const samp = p.g ? '' : sn(p.a, 'sampler')
    // Linear, clamp-to-edge filtering over the same R8 texels. Both neighbours stay in
    // the row, including the last word, and a GPU copy may have padded rows.
    const read = (at: string) => {
      if (!p.g) return `let d=textureSample(${tex},${samp},${at}).x;`
      const tap = (x: string, y: string) => `f32((${tex}[${y}*fw+(${x}>>2u)]>>((${x}&3u)*8u))&255u)`
      return (
        `let fs=${sn(p.g)}.xy;let fg=clamp((${at})*fs-0.5,vec2f(0.0),fs-1.0);` +
        `let fw=${sn(p.h)}>>2u;let fi=vec2u(fg);let fj=min(fi+1u,vec2u(fs)-1u);let fr=fract(fg);` +
        `let fa=mix(${tap('fi.x', 'fi.y')},${tap('fj.x', 'fi.y')},fr.x);` +
        `let fb=mix(${tap('fi.x', 'fj.y')},${tap('fj.x', 'fj.y')},fr.x);let d=mix(fa,fb,fr.y)/255.0;`
      )
    }
    const pm = sn(p.c, 'vec4')
    const crv = sn(p.d, 'vec4')
    const uv = vary(b, 0, 'fragment')
    const ink = vary(b, 1, 'fragment')
    const derivCore =
      `let st=inverseSqrt(max(fma(dx,dx,dy*dy),vec2f(1e-18)));` +
      `let pr=max(dot(${pm}.xy,st),1.0);let sb=${pm}.z*saturate(2.0-pr);`
    const covExpr = `saturate(fma(pr,d,min((sb+0.5)-pr*${pm}.w,0.0)))`
    const sampleBase = `let dx=dpdx(${uv});let dy=dpdy(${uv});`
    const di = sn(p.e, 'vec4')
    const dilate = `let act=pr<${di}.z;let rs=select(0.0,min(pr*${di}.x,${di}.y),act);`
    const steepen = `let ic=1.0/select(1.0,clamp(pr-rs*2.0,0.25,1.0),act);`
    let pre: string
    let inner = p.e ? steepen : derivCore
    let cov = p.e ? `saturate(fma(pr*ic,d,min(ic*((sb+rs)-pr*${pm}.w)+0.5,0.0)))` : covExpr
    if (p.f) {
      // 'high': four taps on a rotated grid, 1/8 and 3/8 of a pixel along each UV axis, each with
      // half a pixel of ramp, from the mip level of that footprint.
      const tap = (at: string) => `textureSampleLevel(${tex},${samp},at+sv*vec2f(${at}),lv).x`
      pre =
        `${sampleBase}${derivCore}${p.e ? dilate + steepen : 'const rs=0.0;const ic=1.0;'}` +
        `let ax=${pm}.xy*st;let sv=(1.0/st)*0.125;let at=${uv}+dy*rs;` +
        `let lv=log2(${sn(p.f, 'vec4')}.z/min(min(ax.x,ax.y),max(ax.x,ax.y)*0.5));` +
        `let d=dot(saturate(2.0*pr*ic*vec4f(${tap('-1,-3')},${tap('3,-1')},${tap('-3,1')},${tap('1,3')})` +
        `+min(2.0*ic*((sb+rs)-pr*${pm}.w)+0.5,0.0)),vec4f(0.25));`
      inner = ''
      cov = 'd'
    } else {
      pre = p.e
        ? `${sampleBase}${derivCore}${dilate}${read(`${uv}+dy*rs`)}`
        : `${read(uv)}${sampleBase}`
    }
    let code: string
    if (!hasTone) {
      code = `${pre}var cov=0.0;if(d>0.0){${inner}cov=${cov};}`
    } else {
      const terms = vary(b, 2, 'fragment')
      code =
        `${pre}var oa=0.0;if(d>0.0){${inner}` +
        `let tz=${p.e ? `select(0.0,${terms}.z,act)` : `${terms}.z`};let cov=${cov};` +
        `if(cov>=1.0&&${ink}.a>=1.0){oa=1.0;}else if(cov>0.0){` +
        `let mk=fma(tz*cov,1.0-cov,cov);let mka=mk*${ink}.a;let y=${terms}.x*mka;` +
        `oa=min(1.0,mka*(${crv}.z+${terms}.y*fma(y,fma(y,0.305306011,${crv}.y),${crv}.x)));}}`
    }
    code += `let out=vec4f(${ink}.rgb,${hasTone ? 'oa' : `cov*${ink}.a`}*${crv}.w);`
    b.addLineFlowCode(code + '\n', this)
    return 'out'
  }
}

/**
 * Whether minified text samples the atlas's mipmaps, whose texels blur the field beyond the
 * support box of a slot: about a pixel of faint halo around small glyphs, which only whole
 * quads keep.
 */
const blurred = (atlas: Texture): boolean =>
  atlas.minFilter !== LinearFilter &&
  atlas.minFilter !== NearestFilter &&
  (atlas.generateMipmaps || atlas.mipmaps.length > 1)

class HoistNode extends Node {
  static readonly type = 'UltraSdfHoistNode'

  constructor(readonly nodes: readonly Node[]) {
    super('void')
  }

  override generate(builder: NodeBuilder): string {
    for (const node of this.nodes) node.build(builder, 'void')
    return ''
  }
}

/**
 * The position graph, with the geometry of the build it is set up in handed over first: the
 * vertex extension is JavaScript run while the graph is set up, and reads the attributes there.
 */
class GeometryProbeNode extends Node {
  static readonly type = 'UltraTextGeometryProbeNode'
  readonly #p: Node
  readonly #c: (geometry: GlyphGeometry, builder: NodeBuilder) => void

  constructor(positionNode: Node, probe: (geometry: GlyphGeometry, builder: NodeBuilder) => void) {
    super()
    this.#p = positionNode
    this.#c = probe
  }

  override getNodeType(builder: NodeBuilder): string {
    return this.#p.getNodeType(builder)
  }

  override setup(builder: NodeBuilder): Node {
    this.#c((builder as { geometry?: GlyphGeometry }).geometry ?? null, builder)
    return this.#p
  }
}

/** Stores a value in its slot; 1 when it differs from the one seen before. */
function see(seen: Float64Array, slot: number, value: number): number {
  if (seen[slot] === value) return 0
  seen[slot] = value
  return 1
}

function see3(
  seen: Float64Array,
  slot: number,
  v: { readonly x: number; readonly y: number; readonly z: number },
): number {
  return see(seen, slot, v.x) | see(seen, slot + 1, v.y) | see(seen, slot + 2, v.z)
}

/** Whether a motion runs that moves glyphs out of their line, which needs the clip. */
const slides = (material: SdfTextMaterial): boolean =>
  material.animated && material.motionMode.value >= 4 && material.motionMode.value <= 7

/** Retained single-channel SDF text with TSL motion, clipping, and shadows. */
export class SdfTextMaterial extends GlyphTextMaterial {
  readonly #th: UniformNode<'float', number> = uniform(0.5)
  readonly #sc: UniformNode<'float', number> = uniform(0.5)
  readonly #sd: UniformNode<'float', number> = uniform(0)
  readonly #ur: UniformNode<'vec2', Vector2> = uniform(new Vector2())
  readonly #vc: boolean
  readonly #rl: boolean
  readonly #rm: boolean
  readonly #cs: boolean
  readonly #at: Texture
  readonly #aw: number
  readonly #ah: number
  readonly #px: number
  readonly #bs: number
  #ld: number | null = null
  #mv: Projection | null = null
  #stride: UniformNode<'uint', number> | null = null
  #dp: UniformNode<'float', number> | null = null
  #vt: UniformNode<'vec4', Vector4> | null = null
  #vr: UniformNode<'vec4', Vector4> | null = null
  #v0: UniformNode<'vec4', Vector4> | null = null
  #fp: UniformNode<'vec4', Vector4> | null = null
  #fc: UniformNode<'vec4', Vector4> | null = null
  #fd: UniformNode<'vec4', Vector4> | null = null
  #sg: StorageBufferNode<'vec4'> | null = null
  #sn: Node | null = null
  #fieldNode: Node | null = null
  #sr = 1
  #re: ToneFrameRenderer | null = null
  #ss: ToneFrameScene | null = null
  readonly #sk = new Float64Array(20)
  #bf: (() => void) | null = null
  /** Whether Three may hold the program key that texts of one configuration share. */
  #sharedKey = false
  readonly quality: SdfTextQuality

  get threshold(): UniformNode<'float', number> {
    return this.#th
  }
  get shadowCutoff(): UniformNode<'float', number> {
    return this.#sc
  }
  get stemDarkening(): UniformNode<'float', number> {
    return this.#sd
  }
  get unitRange(): UniformNode<'vec2', Vector2> {
    return this.#ur
  }

  override setMotion(options: SdfMotionOptions): this {
    const wasSlide = slides(this)
    super.setMotion(options)
    if (!wasSlide && slides(this)) this.needsUpdate = true
    return this
  }

  /** @internal */
  protected override copySubclassUniforms(target: this): void {
    target.threshold.value = this.#th.value
    target.shadowCutoff.value = this.#sc.value
    target.stemDarkening.value = this.#sd.value
  }

  override lockUniformDepth(depth: number | null): void {
    super.lockUniformDepth(depth)
    if (this.#ld !== depth) this.#sr++
    this.#ld = depth
  }

  /**
   * @internal Not a look: the revision of the values `#fs` hands the streamlined
   * program. three writes an object's uniforms again when a material property it watches has
   * changed, and reads each once per render; `shininess` is one of them that flat text has no
   * other use for. Reading it compares the knobs and the tone with the values last seen, so a
   * change made any way, also in place, reaches every object the material draws.
   */
  #syncSeen(): number {
    const seen = this.#sk
    const tone = this.tone
    const range = this.#ur.value
    let changed =
      see(seen, 0, this.#th.value) |
      see(seen, 1, this.#sd.value) |
      see(seen, 2, range.x) |
      see(seen, 3, range.y) |
      see(seen, 19, atlasVersion(this.#at))
    if (tone) {
      changed |=
        see3(seen, 4, tone.ink.value) |
        see3(seen, 7, tone.curve.value) |
        see3(seen, 10, tone.dilation.value)
    }
    if (this.animated) {
      const mv = this.motionNodes()
      for (let i = 0; i < 5; i++) changed |= see(seen, 13 + i, mv[i]!.value)
      changed |= see(seen, 18, this.maxSequence.value)
    }
    return changed
  }

  get shininess(): number {
    const renderer = this.#re
    if (!renderer) return this.#sr
    this.tone?.frame(renderer, this.#ss)
    if (this.#syncSeen()) this.#sr++
    return this.#sr
  }

  /**
   * Hands the streamlined program the values of the material that draws. Materials of one
   * configuration share that program (see `customProgramCacheKey`), and three keeps the nodes
   * of the first one it built, so those nodes carry whichever material an object is refreshed
   * for: its atlas, ranges, tone and depth, written before the object's bindings update.
   */
  #fs(
    material: unknown,
    object: unknown,
    camera: unknown,
    renderer: unknown,
    scene: unknown,
  ): Texture {
    const m = material instanceof SdfTextMaterial ? material : this
    const cam = camera as {
      readonly projectionMatrix?: Matrix4
      readonly matrixWorldInverse?: Matrix4
    } | null
    const mw = (object as { readonly matrixWorld?: Matrix4 } | null)?.matrixWorld
    if (this.#mv && cam?.projectionMatrix && cam.matrixWorldInverse && mw) {
      const matrix = 'value' in this.#mv ? this.#mv.value : projection
      matrix.multiplyMatrices(cam.projectionMatrix, cam.matrixWorldInverse).multiply(mw)
      if (!('value' in this.#mv)) {
        for (let i = 0; i < 4; i++) this.#mv[i]!.value.fromArray(matrix.elements, i * 4)
      }
    }
    const stem = m.#sd.value
    const threshold = m.#th.value
    const range = m.#ur.value
    this.#fp?.value.set(range.x * 0.5, range.y * 0.5, stem, threshold)
    this.#vr?.value.set(
      m.#aw,
      m.#ah,
      m.quality === 'high'
        ? m.#px / 8
        : threshold >= 0.5 && m.#px > 0
          ? m.#px * 0.5 + 0.75 + 0.006 * m.#bs
          : 0,
      0.54 + stem,
    )
    if (this.#stride) this.#stride.value = atlasField(m.#at)?.stride ?? 0
    const z =
      m.#ld ?? (object as { geometry?: GlyphGeometry } | null)?.geometry?.[UNIFORM_DEPTH] ?? 0
    if (this.#dp && this.#dp.value !== z) this.#dp.value = z
    if (m.animated) {
      const mv = m.motionNodes()
      this.#v0?.value.set(
        mv[0].value > 0.5 ? mv[1].value : 0,
        mv[2].value,
        mv[3].value,
        mv[4].value,
      )
    }
    this.#fc?.value.set(0, 0, 0, m.opacity)
    const tone = m.tone
    if (tone) {
      tone.frame(renderer as ToneFrameRenderer | null, scene as ToneFrameScene | null)
      const ink = tone.ink.value
      this.#vt?.value.set(ink.x, ink.y, ink.z, z)
      const curve = tone.curve.value
      this.#fc?.value.set(curve.x, curve.y, curve.z, m.opacity)
      const dilation = tone.dilation.value
      if (this.#fd) {
        const emScale = m.#bs / m.#px
        this.#fd.value.set(dilation.x * emScale, dilation.y, dilation.z / emScale, m.#px)
      }
    }
    if (renderer) {
      const firstAttach = m.#re === null
      m.#re = renderer as ToneFrameRenderer
      m.#ss = scene as ToneFrameScene | null
      if (firstAttach) m.#syncSeen()
    }
    return m.#at
  }

  #ho(): boolean {
    if (
      !this.#bf ||
      slides(this) ||
      typeof (this as { setupObserver?: unknown }).setupObserver !== 'function' ||
      !this.transparent ||
      this.depthWrite ||
      this.wireframe ||
      this.premultipliedAlpha ||
      this.alphaHash ||
      this.alphaTest > 0 ||
      this.vertexColors ||
      this.lights ||
      this.toneMapped
    ) {
      return true
    }
    const ext = this as unknown as { displacementMap?: unknown; emissiveNode?: unknown }
    return Boolean(
      this.alphaTestNode ??
      this.opacityNode ??
      this.vertexNode ??
      this.fragmentNode ??
      this.outputNode ??
      this.geometryNode ??
      this.depthNode ??
      this.mrtNode ??
      this.lightsNode ??
      this.envNode ??
      this.envMap ??
      this.backdropNode ??
      ext.displacementMap ??
      ext.emissiveNode,
    )
  }

  override customProgramCacheKey(): string {
    if (this.#ho()) {
      this.#ef()
      return super.customProgramCacheKey()
    }
    const tone = this.tone
    const motionKey = this.animated ? (this.#rm ? 'r' : 'm') : 's'
    this.#sharedKey = true
    return `${this.type}:${this.#cs ? 1 : 0}:${motionKey}:${tone ? (tone.dilates ? 'd' : 't') : '0'}${this.quality === 'high' ? 'h' : fieldSource(this.#at) ? 'f' : ''}`
  }

  #cu(builder: NodeBuilder): boolean {
    const b = builder as unknown as {
      readonly renderer?: {
        readonly backend?: { readonly isWebGPUBackend?: boolean }
        readonly logarithmicDepthBuffer?: boolean
        readonly shadowMap?: { readonly enabled?: boolean }
        getRenderTarget?(): { readonly textures?: readonly unknown[] } | null
        getMRT?(): unknown
      }
      readonly material?: { readonly isShadowPassMaterial?: boolean }
      readonly object?: {
        readonly isSkinnedMesh?: boolean
        readonly isInstancedMesh?: boolean
        readonly isBatchedMesh?: boolean
        readonly instanceColor?: unknown
      } | null
      readonly camera?: { readonly isArrayCamera?: boolean } | null
      readonly context?: { readonly modelViewMatrix?: unknown } | null
      readonly stack?: unknown
      readonly geometry?: GlyphGeometry
      readonly fogNode?: Node | null
      readonly clippingContext?: {
        readonly unionPlanes: readonly unknown[]
        readonly intersectionPlanes: readonly unknown[]
      } | null
    } & Readonly<Partial<Record<(typeof BUILDER_FNS)[number], unknown>>>
    const renderer = b.renderer
    const ma = b.geometry?.morphAttributes
    if (
      this.#ho() ||
      !renderer?.backend?.isWebGPUBackend ||
      typeof renderer.getRenderTarget !== 'function' ||
      typeof renderer.getMRT !== 'function' ||
      !ColorManagement.enabled ||
      ColorManagement.workingColorSpace !== LinearSRGBColorSpace ||
      b.material?.isShadowPassMaterial ||
      // Only a shadow map needs the full graph. Its pass reads the lazy nodes, which builds them
      // even when an app turns shadows on after the first draw.
      (this.#cs &&
        renderer.shadowMap?.enabled !== false &&
        !isBatchedGlyphGeometry(b.geometry ?? null)) ||
      (this.fog && b.fogNode) ||
      renderer.logarithmicDepthBuffer ||
      b.camera?.isArrayCamera ||
      !b.context ||
      typeof b.context !== 'object' ||
      b.context.modelViewMatrix ||
      !b.stack ||
      typeof b.stack !== 'object' ||
      BUILDER_FNS.some((name) => typeof b[name] !== 'function') ||
      b.object?.isSkinnedMesh ||
      b.object?.isInstancedMesh ||
      b.object?.isBatchedMesh ||
      b.object?.instanceColor ||
      ma?.position ||
      ma?.normal ||
      ma?.color
    ) {
      return false
    }
    const clipCtx = b.clippingContext
    if (clipCtx && (clipCtx.unionPlanes.length > 0 || clipCtx.intersectionPlanes.length > 0)) {
      return false
    }
    const rt = renderer.getRenderTarget()
    return !rt || (Array.isArray(rt.textures) && rt.textures.length <= 1 && !renderer.getMRT())
  }

  override setup(builder: NodeBuilder): void {
    if (!this.#cu(builder)) {
      // Three asks for the program key before setup and keeps it until the material's version
      // changes. Only the streamlined graph switches atlases per draw, so a graph that binds
      // this material's atlas must not be cached under the shared key.
      if (this.#sharedKey)
        (builder as NodeBuilder & { objectSpecific: boolean }).objectSpecific = true
      this.#ef()
      super.setup(builder)
      return
    }
    this.#su(builder)
  }

  #ef(): void {
    const build = this.#bf
    if (!build) return
    this.#bf = null
    for (const key of LAZY_NODE_KEYS) {
      Object.defineProperty(this, key, {
        configurable: true,
        enumerable: true,
        writable: true,
        value: null,
      })
    }
    build()
  }

  #su(builder: NodeBuilder): void {
    const b = builder as unknown as {
      readonly renderer: {
        backend: {
          device?: {
            limits?: {
              maxStorageBuffersInFragmentStage?: number
              maxStorageBuffersPerShaderStage?: number
            }
          }
        }
      }
      isAvailable?(name: string): boolean
      readonly geometry?: GlyphGeometry
      readonly context: {
        clipSpace?: Node<'vec4'>
        getOutput?: (node: Node, b: NodeBuilder) => Node
      }
      readonly stack: { outputNode: Node }
      addStack(): void
      removeStack(): Node
      addFlow(stage: 'vertex' | 'fragment', node: Node): void
      observer: unknown
    }
    const geom = b.geometry ?? null
    const hasClip = !geom || geom.hasAttribute('sdfClip')
    const hasMeta = !geom || geom.hasAttribute('sdfMeta')
    const isBatched = isBatchedGlyphGeometry(geom)
    const hasMotion = this.animated
    const hasRunMotion = hasMotion && this.#rm && (!geom || geom.hasAttribute('sdfRunMotion'))
    // The mip levels of 'high' blur the field past the support box: its quads stay whole.
    const high = this.quality === 'high'
    const hasTrim = !high && !hasRunMotion && (!geom || geom.hasAttribute('sdfTrim'))
    const tone = this.tone

    // Every value below is written by `#fs` for the material an object draws with.
    const limits = b.renderer.backend.device?.limits
    const field =
      !high &&
      limits?.maxStorageBuffersInFragmentStage !== 0 &&
      limits?.maxStorageBuffersPerShaderStage !== 0 &&
      b.isAvailable?.('storageBuffer')
        ? atlasField(this.#at, b.renderer)
        : undefined
    const uv4 = () => uniform(new Vector4())
    const mvpUniform = (this.#mv ??= field ? [uv4(), uv4(), uv4(), uv4()] : uniform(new Matrix4()))
    let depthUniform: UniformNode<'float', number> | null = null
    let vertToneNode: UniformNode<'vec4', Vector4> | null = null
    if (tone) vertToneNode = this.#vt ??= uv4()
    else if (!hasMeta) depthUniform = this.#dp ??= uniform(0)

    let groupNode: StorageBufferNode<'vec4'> | null = null
    if (isBatched) groupNode = this.#sg ??= createGroupTransformsNode()

    const vertTrim: UniformNode<'vec4', Vector4> | null = hasTrim ? (this.#vr ??= uv4()) : null
    const vertMotion0: UniformNode<'vec4', Vector4> | null = hasMotion ? (this.#v0 ??= uv4()) : null

    const fragParams0 = (this.#fp ??= uv4())
    // The tone curve, with the material's opacity in `w`.
    const fragCurve = (this.#fc ??= uv4())
    let fragDilation: UniformNode<'vec4', Vector4> | null = null
    if (tone) {
      if (tone.dilates) fragDilation = this.#fd ??= uv4()
    }

    const hasTone = !!tone

    b.addStack()
    const vertNode = new SdfStreamVertexNode(
      (hasTone ? 1 : 0) |
        (hasTrim ? 2 : 0) |
        (hasClip ? 4 : 0) |
        (hasMeta ? 8 : 0) |
        (isBatched ? 16 : 0) |
        (hasMotion ? 32 : 0) |
        (hasRunMotion ? 64 : 0),
      mvpUniform,
      depthUniform,
      vertToneNode,
      vertTrim,
      hasTrim ? fragDilation : null,
      vertMotion0,
      groupNode,
    )
    b.context.clipSpace = vertNode as unknown as Node<'vec4'>
    b.stack.outputNode = vertNode
    b.addFlow('vertex', b.removeStack())

    b.addStack()
    const size = field ? (this.#vr ??= uv4()) : null
    const stride = field ? (this.#stride ??= uniform(0, 'uint')) : null
    // The same material may also be drawn by a renderer without fragment storage.
    const texNode = field
      ? (this.#fieldNode ??= attributeStorage(field.attribute, 'uint')
          .toReadOnly()
          .setName('sdfField')
          .onObjectUpdate(
            ({ material, object, camera, renderer, scene }) =>
              atlasField(this.#fs(material, object, camera, renderer, scene), renderer)?.attribute,
          ))
      : (this.#sn ??= texture(this.#at, vec2(0)).onObjectUpdate(
          ({ material, object, camera, renderer, scene }) =>
            this.#fs(material, object, camera, renderer, scene),
        ) as unknown as Node)
    this.#fs(this, null, null, null, null)
    const fragNode = new SdfStreamFragmentNode(
      texNode,
      fragParams0,
      fragCurve,
      fragDilation,
      hasTone,
      high ? (this.#vr ??= uv4()) : null,
      size,
      stride,
    )
    const getOutput = b.context.getOutput
    b.stack.outputNode = getOutput ? getOutput(fragNode, builder) : fragNode
    b.addFlow('fragment', b.removeStack())
    const obs = this.setupObserver(builder) as unknown as StreamObserverLike | null | undefined
    if (obs && typeof obs === 'object' && typeof obs.needsRefresh === 'function') {
      obs.refreshUniforms = STREAM_REFRESH_UNIFORMS
      const baseNeedsRefresh = obs.needsRefresh.bind(obs)
      const fullRefresh = typeof obs.renderId === 'number' ? 2 : true
      const camState = new WeakMap<object, [Matrix4, Matrix4]>()
      obs.needsRefresh = (ro, frame) => {
        const res = baseNeedsRefresh(ro, frame)
        const cam = frame?.camera ?? ro.camera
        if (!cam?.projectionMatrix || !cam.matrixWorldInverse) return res
        const prev = camState.get(ro)
        if (!prev) {
          camState.set(ro, [cam.projectionMatrix.clone(), cam.matrixWorldInverse.clone()])
          return res
        }
        if (!prev[0].equals(cam.projectionMatrix) || !prev[1].equals(cam.matrixWorldInverse)) {
          prev[0].copy(cam.projectionMatrix)
          prev[1].copy(cam.matrixWorldInverse)
          return fullRefresh
        }
        return res
      }
    }
    b.observer = obs
  }

  /** @internal Skips `vUltraTextLocal` when vertex clipping covers the clip (or `sdfClip` is absent) and fills do not read it. */
  protected override needsLocalVarying(builder: NodeBuilder): boolean {
    if (this.#rl) return true
    const geometry = (builder as { geometry?: { hasAttribute(name: string): boolean } | null })
      .geometry
    if (geometry && !geometry.hasAttribute('sdfClip')) return false
    return !(this.#vc && blendsWithoutDiscard(this, builder))
  }

  /**
   * Keeps beauty alpha-blended draws discard-free on TBDR GPUs (`insideClip` gates `colorNode.a`
   * to 0 unless already clipped in vertex), while depth-writing, wireframe, shadow, and
   * multiple-output passes keep `maskNode` early discard.
   */
  override setupDiffuseColor(builder: NodeBuilder): void {
    runBeautyClipDiffuseColor(this, builder, this.#vc ? null : this.insideClip, () => {
      super.setupDiffuseColor(builder)
    })
  }

  constructor(options: SdfTextMaterialOptions) {
    const outline = options.outline
    const shadow = options.dropShadow
    const width = outline ? (outline.width ?? 1) : 0
    const offsetX = shadow ? (shadow.offsetX ?? 2) : 0
    const offsetY = shadow ? (shadow.offsetY ?? -2) : 0
    const outlineOpacity = outline?.opacity ?? 1
    const shadowOpacity = shadow?.opacity ?? 0.5
    const outlineBlur = outline ? (outline.blur ?? 0) : 0
    const shadowBlur = shadow ? (shadow.blur ?? 0) : 0
    if (
      ![width, offsetX, offsetY, outlineOpacity, shadowOpacity, outlineBlur, shadowBlur].every(
        Number.isFinite,
      ) ||
      width < 0 ||
      outlineBlur < 0 ||
      shadowBlur < 0
    ) {
      throw new RangeError('SdfTextMaterial: effects must be finite with width/blur >= 0')
    }
    const castShadow = options.castShadow !== false
    const effects = outline !== undefined || shadow !== undefined
    const layer = options.colorLayer
    const shapeTop: unknown = options.shapeTop ?? options.atlas.userData['ultraShapeTop']
    const shaped = typeof shapeTop === 'number'
    const isBlurred = blurred(options.atlas)
    const hasRunMotion = options.runMotion ?? options.textShaping === 'browser'
    const high = options.quality === 'high'
    const staticCleanBase =
      !effects &&
      !layer &&
      !options.fill &&
      !(options.vertex ?? options.transforms) &&
      isBlurred === high &&
      !(options.tone !== false && shaped) &&
      !options.keepGlyph &&
      !options.billboard &&
      options.sizeAttenuation !== false
    // Whether quads may shrink to their glyphs' support boxes (`sdfTrim`): effect quads reach
    // past the cell, standalone run motion omits `sdfTrim`, and mipmaps blur the field past the
    // box. Size-switched companions allocate `sdfTrim` alongside `sdfRunMotion` (7–8 VBs).
    const trimmable = !effects && !isBlurred && (!hasRunMotion || Boolean(options.keepGlyph))
    const built: {
      g?: GlyphGeometry
      c?: boolean
      v?: boolean
    } = {}
    let glyphUvRect: Node<'vec4'>
    let uvVarying: Node<'vec2'>
    let uvBounds: Node<'vec4'> | null = null
    let uvPerLocal: Node<'vec2'> | null = null
    let inBand: Node<'float'> | null = null
    let inShapes: Node<'float'> | null = null
    // Half a texel inside the glyph's cell, where the quad reaches past it.
    const insideTexels = (uv: Node<'vec2'>): Node<'vec2'> => {
      const halfTexel = vec2(0.5 / options.atlasWidth, 0.5 / options.atlasHeight)
      if (!uvBounds) return uv
      return clamp(uv, uvBounds.xy.add(halfTexel), uvBounds.zw.sub(halfTexel))
    }
    let paint: GlyphPaintExtension | undefined
    let extendVertex: GlyphVertexExtension
    const initVertexNodes = () => {
      glyphUvRect = attribute<'vec4'>('sdfUvRect', 'vec4')
      uvVarying = varyingProperty('vec2', 'vUltraSdfUv')
      uvBounds = effects ? varyingProperty('vec4', 'vUltraSdfUvBounds') : null
      uvPerLocal = effects ? varyingProperty('vec2', 'vUltraSdfUvPerLocal') : null
      inBand = layer
        ? varying(
            step(
              uniform((layer.top + 0.5) / options.atlasHeight),
              min(glyphUvRect.y, glyphUvRect.w),
            ),
            'vUltraColorGlyph',
          ).setInterpolation('flat', 'either')
        : null
      const bandMap = layer
        ? uniform(new Vector2(options.atlasHeight / layer.height, layer.top / layer.height))
        : null
      // Monochrome shapes keep their baked coverage where text takes a tone. Their rows lie
      // below the text and above the colour band, from the one the atlas names; a texture from
      // `buildSdfAtlas` repeats it for a caller that passes no `shapeTop`. Only a toned shader
      // whose atlas carries monochrome shapes emits the flag, flat from `either` vertex like
      // GlyphTextMaterial's; when `shapeTop` is undefined no `vUltraShapeGlyph` varying or
      // fragment mix is emitted.
      inShapes =
        options.tone !== false && shaped
          ? varying(
              step(
                uniform((shapeTop + 0.5) / options.atlasHeight),
                min(glyphUvRect.y, glyphUvRect.w),
              ),
              'vUltraShapeGlyph',
            ).setInterpolation('flat', 'either')
          : null
      paint = layer
        ? (css, tone) => {
            const safeUv = insideTexels(uvVarying)
            const bandUv = vec2(safeUv.x, safeUv.y.mul(bandMap!.x).sub(bandMap!.y))
            const scale = vec2(1, bandMap!.x)
            const dx = dFdx(uvVarying).mul(scale).toConst()
            const dy = dFdy(uvVarying).mul(scale).toConst()
            const sample = texture(layer.texture, bandUv).grad(dx, dy)
            // Hoist explicit derivatives in uniform flow via `HoistNode`, then guard the
            // colour-band fetch with a branching `ConditionalNode` so monochrome glyphs
            // execute zero colour-band texture samples.
            const texel = (
              inBand!
                .greaterThan(0.5)
                .select(sample, vec4(0))
                .bypass(new HoistNode([dx, dy])) as unknown as Node<'vec4'>
            ).toConst()
            const weight = texel.a.toConst()
            const rgb = css.mul(weight.oneMinus()).add(texel.rgb)
            return layer.ink ? layer.ink(safeUv, rgb, weight, tone) : { rgb, weight }
          }
        : undefined
      extendVertex = (quad, rect, position, _depth, motionScale, fillUv) => {
        const uvSpan = glyphUvRect.zw.sub(glyphUvRect.xy)
        if (uvBounds && uvPerLocal) {
          const size = rect.zw.sub(rect.xy).max(1e-6)
          const blurPad = Math.max(outlineBlur, shadowBlur)
          const padding = vec2(
            width + blurPad + Math.abs(offsetX),
            width + blurPad + Math.abs(offsetY),
          )
          const extra = quad.mul(2).sub(1).mul(padding)
          uvPerLocal.assign(uvSpan.div(size))
          uvBounds.assign(
            vec4(min(glyphUvRect.xy, glyphUvRect.zw), max(glyphUvRect.xy, glyphUvRect.zw)),
          )
          const expandedQuad = quad.add(extra.div(size))
          fillUv?.assign(expandedQuad)
          uvVarying.assign(glyphUvRect.xy.add(uvSpan.mul(expandedQuad)))
          return position.add(options.motion === false ? extra : extra.mul(motionScale))
        }
        const hasTrim = !!(
          built.g?.hasAttribute('sdfTrim') &&
          !isBlurred &&
          !(isBatchedGlyphGeometry(built.g) && hasRunMotion && built.g.hasAttribute('sdfClip'))
        )
        const clipInVertex = built.v === true
        if (hasTrim || clipInVertex) {
          const span = hasTrim ? uvSpan.toConst() : uvSpan
          let trimLimits: Node<'vec4'> | null = null
          let inside: Node<'bool'> | null = null
          if (hasTrim) {
            // Most of a glyph's quad is empty field, which every fragment there samples to no
            // coverage. `sdfTrim` is the slot's support box in the order and units of the UV
            // rect, the macOS rise included: the quad shrinks to it, in quad units. A box outside
            // this instance's slot (a UV rect rewritten to another glyph) leaves the whole quad.
            // 'high' samples a quarter pixel around each fragment: half the field's range more
            // covers that down to about 6 pixels per em at the default bake.
            const trim = attribute<'vec4'>('sdfTrim', 'vec4')
            const bounds = trim.sub(glyphUvRect.xyxy).div(vec4(span, span)).toConst()
            const sum = bounds.xy.add(bounds.zw).sub(1).abs().toConst()
            inside = max(sum.x, sum.y).lessThan(1)
            const reach =
              !built.c && this.quality === 'high'
                ? this.unitRange.mul(0.5).div(span.abs()).toConst()
                : null
            const rawTrimLimits = saturate(reach ? bounds.add(vec4(reach.negate(), reach)) : bounds)
            trimLimits = clipInVertex ? rawTrimLimits : rawTrimLimits.toConst()
          }
          const rectSpan = clipInVertex ? rect.zw.sub(rect.xy).toConst() : rect.zw.sub(rect.xy)
          let trimmed: Node<'vec2'>
          if (clipInVertex) {
            const safeRectSpan = rectSpan.max(1e-6).toConst()
            const clipBounds = attribute<'vec4'>('sdfClip', 'vec4')
              .sub(rect.xyxy)
              .div(vec4(safeRectSpan, safeRectSpan))
              .toConst()
            const effTrim =
              trimLimits && inside
                ? inside
                    .select(trimLimits, vec4(0, 0, 1, 1))
                    .context({ uniformFlow: true })
                    .toConst()
                : null
            const lo = saturate(effTrim ? max(effTrim.xy, clipBounds.xy) : clipBounds.xy).toConst()
            const hi = max(lo, saturate(effTrim ? min(effTrim.zw, clipBounds.zw) : clipBounds.zw))
            trimmed = mix(lo, hi, quad).toConst()
          } else {
            trimmed = inside!
              .select(mix(trimLimits!.xy, trimLimits!.zw, quad), quad)
              .context({ uniformFlow: true })
              .toConst()
          }
          fillUv?.assign(trimmed)
          uvVarying.assign(glyphUvRect.xy.add(span.mul(trimmed)))
          // The quad's own size times the motion's scale: exact for every motion mode, whose
          // centre stays the untrimmed rect's.
          if (options.motion === false) return rect.xy.add(rectSpan.mul(trimmed))
          const step = rectSpan.mul(trimmed.sub(quad))
          return position.add(step.mul(motionScale))
        }
        uvVarying.assign(glyphUvRect.xy.add(uvSpan.mul(quad)))
      }
    }
    if (!staticCleanBase) initVertexNodes()
    super(
      options,
      (quad, rect, position, depth, motionScale, fillUv, builder) =>
        extendVertex(quad, rect, position, depth, motionScale, fillUv, builder),
      undefined,
      staticCleanBase ? undefined : paint!,
      staticCleanBase,
    )
    this.#vc = options.motion === false && !effects && !options.vertex
    this.name = 'ultra-text TSL runtime SDF text'
    this.#at = options.atlas
    this.#aw = options.atlasWidth
    this.#ah = options.atlasHeight
    this.#px = options.pxRange
    this.#bs = options.bakeSize ?? 96
    this.threshold.value = options.threshold ?? 0.5
    this.shadowCutoff.value = Math.min(1, Math.max(0, options.shadowCutoff ?? 0.5))
    this.stemDarkening.value = Math.max(0, options.stemDarkening ?? 0)
    this.quality = options.quality ?? 'standard'
    this.#rm = hasRunMotion
    this.#cs = castShadow
    this.unitRange.value.set(
      options.pxRange / options.atlasWidth,
      options.pxRange / options.atlasHeight,
    )
    // A fill graph that shows its `position` read keeps the plain assignment. Reads hidden inside
    // opaque nodes are caught when the shader is generated (`GlyphTextMaterial`).
    let readsLocal = false
    if (!staticCleanBase) {
      this.fillNode?.traverse((node) => {
        if ('name' in node && node.name === 'vUltraTextLocal') readsLocal = true
      })
    }
    this.#rl = readsLocal
    const buildRest = () => {
      // Where quads may be trimmed, the geometry decides: a custom geometry without `sdfTrim`
      // keeps the whole quads and the vertex stage it always had. Glyph geometry with run motion
      // has none. A shadow map samples each fragment's own UV, so its quads keep to the support
      // box itself.
      if (trimmable || this.#vc) {
        const graph = this.positionNode!
        const shadowGraph = this.castShadowPositionNode
        this.positionNode = new GeometryProbeNode(graph, (geometry, builder) => {
          built.g = geometry
          built.c = false
          built.v =
            this.#vc &&
            blendsWithoutDiscard(this, builder) &&
            (!geometry || geometry.hasAttribute('sdfClip'))
        })
        if (castShadow && shadowGraph) {
          this.castShadowPositionNode = new GeometryProbeNode(shadowGraph, (geometry) => {
            built.g = geometry
            built.c = true
            built.v = false
          })
        }
      }

      // Texels per pixel along each atlas axis: one over the length of that axis's screen
      // gradient, as Windfoil's pixel box measures it. `fwidth()` is the footprint's bounding box,
      // which reads text turned in its plane up to √2 smaller than it is: a wider ramp, and a
      // stem darkening and tone size gate that moved with the angle. Axis-aligned text gets the
      // same value. Each derivative is its own node, so the shader gains no local and the vertex
      // stage, which shares their numbering, keeps its text.
      // The floor only guards a zero footprint. A larger one, such as 1e-5 on the gradient, capped
      // the range once a texel spanned more than 1e5 / atlasWidth pixels and blurred magnified
      // edges over several pixels, unevenly on a non-square atlas.
      const uvDxFull = uvBounds ? dFdx(uvVarying).toConst() : null
      const uvDyFull = uvBounds ? dFdy(uvVarying).toConst() : null
      const squared = (derivative: typeof dFdx) => derivative(uvVarying).mul(derivative(uvVarying))
      // Colour glyphs sit a little inside the default contour; an explicit threshold moves both.
      const contour = inBand
        ? this.threshold.add(inBand.mul(uniform(options.threshold === undefined ? 0.015 : 0)))
        : this.threshold
      // A slot of the colour band can hold text beside its colour ink, as a shaped line does
      // beside its emoji. The beauty pass therefore tells the two apart per fragment, by the
      // band's own alpha: 1 around colour ink, 0 around foreground ink. Shadow maps keep the
      // row flag.
      const colour = layer ? this.colorWeight : null
      const inkContour = colour
        ? this.threshold.add(colour.mul(uniform(options.threshold === undefined ? 0.015 : 0)))
        : contour
      // 1 where the baked coverage is kept: a shape's rows or colour ink.
      const exact =
        colour && inShapes && inBand
          ? max(inShapes.mul(inBand.oneMinus()), colour)
          : (colour ?? inShapes)
      const tone = this.tone
      // Effect quads reach past the glyph's cell; samples there read nothing.
      const insideCell = (sampleUv: Node<'vec2'>, bounds: Node<'vec4'>): Node<'bool'> =>
        sampleUv.x
          .greaterThanEqual(bounds.x)
          .and(sampleUv.y.greaterThanEqual(bounds.y))
          .and(sampleUv.x.lessThanEqual(bounds.z))
          .and(sampleUv.y.lessThanEqual(bounds.w))
      // Plain beauty taps share a mip level. Clamped effect taps need the
      // original UV gradients to keep their footprint stable across cell edges.
      let sampleLevel: Node<'float'> | undefined
      // The atlas texel under one sample, read with the glyph's own footprint.
      const fieldAt = (sampleUv: Node<'vec2'>, useHoistedGrad = true): Node<'float'> => {
        const sample = texture(options.atlas, insideTexels(sampleUv))
        if (useHoistedGrad && sampleLevel) return sample.level(sampleLevel).r
        if (!uvBounds) return sample.r
        if (useHoistedGrad && uvDxFull && uvDyFull) {
          return high
            ? sample.grad(uvDxFull.mul(0.5), uvDyFull.mul(0.5)).r
            : sample.grad(uvDxFull, uvDyFull).r
        }
        // Shadow maps sample the unmodified field with the full pixel footprint.
        return sample.grad(dFdx(uvVarying), dFdy(uvVarying)).r
      }
      // One pixel of linear ramp across the contour: the coverage of a straight edge. Colour
      // glyphs keep the eased ramp, whose shorter foot hides the ink colour around their texels.
      const contourAt = (
        field: Node<'float'>,
        ramp: Node<'float'>,
        eased: Node<'float'> | null = colour ?? inBand,
        slope: Node<'float'>,
      ): Node<'float'> => {
        const across = slope.mul(field).add(ramp)
        const linear = saturate(across)
        return eased ? mix(linear, smoothstep(0, 1, across), eased) : linear
      }
      const distanceCoverage = (
        sampleUv: Node<'vec2'>,
        ramp: Node<'float'>,
        eased: Node<'float'> | null = colour ?? inBand,
        slope: Node<'float'>,
        useHoistedGrad = true,
      ): Node<'float'> => {
        const alpha = contourAt(fieldAt(sampleUv, useHoistedGrad), ramp, eased, slope)
        return uvBounds ? insideCell(sampleUv, uvBounds).select(alpha, 0) : alpha
      }
      const average = <T extends 'float' | 'vec2'>(taps: readonly Node<T>[]): Node<T> => {
        const [a, b, c, d] = taps as unknown as readonly Node<'float'>[]
        return (b ? a!.add(b).add(c!).add(d!).mul(0.25) : a!) as Node as Node<T>
      }

      // Builds ramp parameters in the active TSL stack (`hoistEffects`: `.toVar()` inside an
      // active `stack()` evaluates once in uniform flow before any `insideCell` branch, keeping
      // effects shaders free of per-tap derivative/ramp duplication; non-effects keeps `.toConst()`).
      const buildRampParams = (hoistEffects: boolean, withBeauty: boolean) => {
        const local = (node: Node<'float'>): Node<'float'> =>
          hoistEffects || effects ? node.toVar() : node.toConst()
        const screenTextureSizeRaw = (
          hoistEffects && uvDxFull && uvDyFull
            ? uvDxFull.mul(uvDxFull).add(uvDyFull.mul(uvDyFull))
            : squared(dFdx).add(squared(dFdy))
        )
          .max(1e-18)
          .inverseSqrt()
        const screenTextureSize = hoistEffects ? screenTextureSizeRaw.toVar() : screenTextureSizeRaw
        const screenPxRange = local(max(dot(this.unitRange, screenTextureSize).mul(0.5), 1))
        const rawStemBoost = this.stemDarkening.mul(saturate(float(2).sub(screenPxRange)))
        // On the default static non-effects non-layer standard path, stemBoost and castRamp each have
        // a single consumer, so omitting their VarNode wrappers trims NodeBuilder graph depth.
        const singleUseScalar =
          options.motion === false &&
          !effects &&
          !hoistEffects &&
          !inBand &&
          !this.tone?.dilates &&
          this.quality !== 'high'
        const stemBoost = singleUseScalar
          ? rawStemBoost
          : local(inBand ? rawStemBoost.mul(inBand.oneMinus()) : rawStemBoost)
        const rampAtEmptyField = (
          edge: Node<'float'>,
          lift: Node<'float'> = stemBoost,
          steep?: Node<'float'>,
          scale: number | Node<'float'> = 1,
          skipLocal = false,
        ) => {
          const reach = screenPxRange.mul(edge)
          const rise = steep ? steep.mul(lift.sub(reach)) : lift.sub(reach)
          const expr = min(
            scale !== 1
              ? rise.mul(scale).add(0.5)
              : steep
                ? rise.add(0.5)
                : lift.add(0.5).sub(reach),
            0,
          )
          return skipLocal ? expr : local(expr)
        }
        const castRamp =
          castShadow || !withBeauty
            ? rampAtEmptyField(contour, stemBoost, undefined, 1, singleUseScalar)
            : null
        if (!withBeauty) {
          return {
            sp: screenPxRange,
            rf: rampAtEmptyField,
            cr: castRamp!,
          }
        }
        // macOS font smoothing, for text ink below the size where the browser stops applying it:
        // the outline grows by d = min(dilationEm ems, dilationPx pixels) to each side, by 2 d
        // upwards and not at all downwards, which is a dilation by d and a rise by d. `smoothed`
        // is 1 where that holds, `rise` is d in screen pixels. Other models add no node here.
        let smoothed: Node<'float'> | undefined
        let rise: Node<'float'> | undefined
        if (tone?.dilates) {
          const emPx = screenPxRange
            .mul(uniform((options.bakeSize ?? 96) / options.pxRange))
            .toConst()
          const small = step(tone.dilation.z, emPx).oneMinus()
          smoothed = local(exact ? small.mul(exact.oneMinus()) : small)
          rise = local(min(emPx.mul(tone.dilation.x), tone.dilation.y).mul(smoothed))
        }
        // The ramp input where the field saturates to 0, the empty rest of the atlas cell, capped
        // at the ramp's foot so that background keeps exactly zero coverage. Uncapped, a glyph a
        // few pixels tall lifted its whole quad to ~3% alpha through stem darkening, and an outline
        // near the range limit to over a third; the mask then kept every fragment of the quad.
        // `lift` moves the contour outwards by that many screen pixels.
        // Each of four subpixels covers a half-pixel ramp. The colour layer
        // still contributes its own filtered alpha and needs the original width.
        const tapScale = high ? (colour ? local(float(2).sub(colour)) : 2) : 1
        // Shadow maps keep the baked contour; only the beauty contour is dilated. A distance field
        // has one offset for every edge: d, which is exact on upright and level strokes.
        const lift = rise ? stemBoost.add(rise) : stemBoost
        // The field reaches zero screenPxRange / 2 pixels outside the contour. Where that is less
        // than the half pixel of ramp plus the dilation, the ramp steepens so that it still starts
        // at the empty field and its middle still lies `rise` outside: s / (s - 2 rise) for s.
        const invClamp = rise
          ? local(float(1).div(clamp(screenPxRange.sub(rise.mul(2)), 0.25, 1)))
          : undefined
        const inkSlope = invClamp ? local(screenPxRange.mul(invClamp)) : undefined
        const beautySlope =
          tapScale === 1
            ? (inkSlope ?? screenPxRange)
            : local((inkSlope ?? screenPxRange).mul(tapScale))
        const fillRamp =
          rise || colour || tapScale !== 1
            ? rampAtEmptyField(inkContour, lift, invClamp, tapScale)
            : (castRamp ?? rampAtEmptyField(contour, stemBoost, undefined, 1, singleUseScalar))
        // Orient the rotated grid along the glyph's UV axes. A four-tap
        // sample spans half a pixel on a square footprint. At a grazing
        // angle the long axis has four distinct strata, so allow a quarter
        // pixel there, without coarsening the short axis a second time.
        const stepUv = high ? screenTextureSize.reciprocal().mul(0.125).toConst() : null
        if (high && !uvBounds) {
          const axes = this.unitRange.mul(screenTextureSize).toConst()
          const span = min(min(axes.x, axes.y), max(axes.x, axes.y).mul(0.5))
          // Colour atlases with different padding share the same shader, e.g.
          // a card and a large hero. Keep the monochrome uniform layout intact.
          const mipScale = options.pxRange * 0.25
          const range = colour ? uniform(mipScale) : float(mipScale)
          sampleLevel = local(range.div(span).log2())
        }
        // The rise samples the field that many pixels lower on screen.
        const inkUvRaw = rise ? uvVarying.sub((uvDyFull ?? dFdy(uvVarying)).mul(rise)) : uvVarying
        const inkUv = rise && hoistEffects ? inkUvRaw.toVar() : inkUvRaw
        // 'high' filters a contour over a 4-rook rotated grid (±1/8, ±3/8 px) so horizontal,
        // vertical and diagonal strokes each see four distinct subpixel strata instead of two.
        const tapsAround = (sampleUv: Node<'vec2'>): Node<'vec2'>[] =>
          stepUv
            ? [
                sampleUv.add(stepUv.mul(vec2(-1, -3))),
                sampleUv.add(stepUv.mul(vec2(3, -1))),
                sampleUv.add(stepUv.mul(vec2(-3, 1))),
                sampleUv.add(stepUv.mul(vec2(1, 3))),
              ]
            : [sampleUv]
        const filteredCoverage = (
          sampleUv: Node<'vec2'>,
          ramp: Node<'float'> = fillRamp,
        ): Node<'float'> =>
          average(
            tapsAround(sampleUv).map((tap) =>
              distanceCoverage(tap, ramp, colour ?? inBand, beautySlope),
            ),
          )
        // Text ink is shown at the weight a browser gives it. Shapes, colour glyphs, outline rings,
        // drop shadows and shadow maps keep the exact coverage. `fold` false where the result is
        // composed with a ring and a drop shadow before the ink's alpha.
        const ink = (baked: Node<'float'>, fold = true): Node<'float'> => {
          const toned = this.toned(baked, this.fillNode?.rgb, smoothed, fold)
          return exact && tone ? mix(toned, baked, exact) : toned
        }
        // The field encodes only half of pxRange outside the contour. Clamp the
        // requested expansion so the outline's contour stays inside it; its ramp
        // is capped at the empty field like the fill's.
        const blurRamp = (edge: Node<'float'>, blurLocal: number) => {
          const halfBlur = local(
            min(
              uvPerLocal!.x.abs().mul((options.atlasWidth * blurLocal) / options.pxRange),
              max(edge.sub(0.01), 0),
            ),
          )
          const slope = local(min(inkSlope ?? screenPxRange, float(0.5).div(max(halfBlur, 1e-6))))
          const ramp = local(min(float(0.5).sub(slope.mul(edge)), 0))
          return [slope, ramp] as const
        }
        return {
          cr: castRamp,
          sp: screenPxRange,
          lf: lift,
          ic: invClamp,
          ts: tapScale,
          bs: beautySlope,
          fr: fillRamp,
          iu: inkUv,
          ta: tapsAround,
          fc: filteredCoverage,
          ik: ink,
          br: blurRamp,
          rf: rampAtEmptyField,
        }
      }

      // An outline and a shadow are as faint as the ink that they belong to.
      const fade = (uv: Node<'vec2'>, opacity: number): Node<'float'> | number => {
        const most = Math.min(1, Math.max(0, opacity))
        return layer?.opacity?.(uv).mul(most) ?? most
      }
      const colorUniform = (c?: ColorRepresentation) => uniform(new Color(c ?? 0x000000))
      const expansion =
        outline && uvPerLocal
          ? min(uvPerLocal.x.abs().mul((options.atlasWidth * width) / options.pxRange), 0.49)
          : null
      const outlineEdge = expansion ? inkContour.sub(expansion) : inkContour

      if (effects && uvPerLocal) {
        const fillOpacity = this.fillNode ? saturate(this.fillNode.a) : float(1)
        const fillColor = this.fillNode?.rgb ?? this.baseColor
        const ringOpacity = fade(uvVarying, outlineOpacity)
        let shadowCastCoverage: Node<'float'> = float(0)
        if (castShadow) {
          const shadowParams = buildRampParams(false, false)
          const shadowFill = distanceCoverage(
            uvVarying,
            shadowParams.cr!,
            inBand,
            shadowParams.sp,
            false,
          ).toConst()
          const castOutlineRamp = expansion
            ? shadowParams.rf(contour.sub(expansion))
            : shadowParams.cr!
          const shadowRing = outline
            ? max(
                distanceCoverage(uvVarying, castOutlineRamp, inBand, shadowParams.sp, false).sub(
                  shadowFill,
                ),
                0,
              ).mul(ringOpacity)
            : float(0)
          shadowCastCoverage = shadowFill.mul(fillOpacity).add(shadowRing)
        }
        const effectsStack = stack()
        const previousStack = getCurrentStack()
        setCurrentStack(effectsStack)
        let b: ReturnType<typeof buildRampParams>
        let softOutline: ReturnType<NonNullable<ReturnType<typeof buildRampParams>['br']>> | null
        let outlineRamp: Node<'float'>
        let shadowBlurRamp: ReturnType<NonNullable<ReturnType<typeof buildRampParams>['br']>> | null
        let shadowUv: Node<'vec2'> | null
        try {
          b = buildRampParams(true, true)
          softOutline = outline && outlineBlur > 0 ? b.br!(outlineEdge, outlineBlur) : null
          outlineRamp = softOutline
            ? softOutline[1]
            : expansion
              ? b.rf(outlineEdge, b.lf, b.ic, b.ts)
              : b.fr!
          shadowBlurRamp =
            shadow && shadowBlur > 0 && uvBounds ? b.br!(inkContour, shadowBlur) : null
          shadowUv = shadow ? b.iu!.sub(uvPerLocal.mul(vec2(offsetX, offsetY))).toVar() : null
        } finally {
          setCurrentStack(previousStack)
        }

        let coverage: Node<'float'>
        let outlined: Node<'float'> | null = null
        if (expansion && uvBounds) {
          const outlineSlope = softOutline ? softOutline[0] : b.bs!
          // The fill and the outline's silhouette are two contours of the same taps. Each tap is
          // read once, in the one branch that skips taps outside the glyph's cell (most of an
          // effect quad), and gives both contours: component for component the sums of
          // filteredCoverage, in the same order.
          const bounds = uvBounds
          const pairs = b.ta!(b.iu!).map((tap) => {
            const field = fieldAt(tap)
            const out = softOutline
              ? smoothstep(0, 1, outlineSlope.mul(field).add(outlineRamp))
              : contourAt(field, outlineRamp, colour ?? inBand, outlineSlope)
            return insideCell(tap, bounds).select(
              vec2(contourAt(field, b.fr!, colour ?? inBand, b.bs!), out),
              vec2(0),
            )
          })
          const sums = average(pairs).toVar()
          coverage = sums.x
          outlined = sums.y
        } else {
          coverage = b.fc!(b.iu!).toConst()
        }
        const inked = tone ? b.ik!(coverage, false).toConst() : coverage
        const fillAlpha = inked.mul(fillOpacity).toConst()
        const silhouette = outlined ? outlined.toConst() : inked
        // The ring is what the exact silhouette shows around the fill as it is drawn.
        let ring = outline ? max(silhouette.sub(inked), 0).mul(ringOpacity).toConst() : float(0)
        const glyphAlpha = outline ? fillAlpha.add(ring).toConst() : fillAlpha
        // Whole SDF effects fold ink alpha into the tone polynomial just like analytic text over
        // an underlay, eliminating luminance pops on translucent ink while keeping opaque ink
        // bit-identical. Ring and shadow keep their unfolded geometric separation.
        const compositeFill =
          !options.underlay && tone ? b.ik!(coverage).mul(fillOpacity).toConst() : fillAlpha
        const compositeGlyph =
          !options.underlay && tone
            ? outline
              ? compositeFill.add(ring).toConst()
              : compositeFill
            : glyphAlpha
        // An underlay draws the ring and shadow alone; analytic text then fills the glyph at the
        // alpha k this coverage gives, toned and folded with the ink's alpha as that fill is, and
        // hides k of whatever lies under it. Drawn over the rest, 1 - k, the two draws blend as
        // the one above does, at any ink alpha. Where k is about 1 the fill hides the underlay,
        // and the ring floods the outline's whole silhouette: it covers what an analytic edge
        // leaves bare where the field rounds a corner.
        const rest = options.underlay
          ? float(1)
              .sub(
                min((tone ? b.ik!(coverage) : coverage).mul(this.inkAlpha()).mul(fillOpacity), 1),
              )
              .toConst()
          : null
        const flood = rest?.lessThan(1e-3)
        const isFlood = !!flood
        if (flood) ring = flood.select(outline ? silhouette.mul(ringOpacity) : 0, ring).toConst()
        let shadowAlpha: Node<'float'>
        if (shadow && shadowUv) {
          let shadowCov: Node<'float'>
          if (shadowBlurRamp && uvBounds) {
            const bounds = uvBounds
            const [shadowSlope, shadowRamp] = shadowBlurRamp
            shadowCov = average(
              b.ta!(shadowUv).map((tap) =>
                insideCell(tap, bounds).select(
                  smoothstep(0, 1, shadowSlope.mul(fieldAt(tap)).add(shadowRamp)),
                  0,
                ),
              ),
            )
          } else {
            shadowCov = b.fc!(shadowUv)
          }
          shadowAlpha = shadowCov
            .mul(fade(shadowUv, shadowOpacity))
            .mul(float(1).sub(flood ? flood.select(ring, glyphAlpha) : glyphAlpha))
            .toConst()
        } else {
          shadowAlpha = float(0).toConst()
        }
        const alpha = (flood ? ring : compositeGlyph).add(shadowAlpha).toConst()
        const outlineInk = outline ? colorUniform(outline.color).mul(ring) : null
        const baseRgb = flood
          ? (outlineInk ?? fillColor.mul(0))
          : outlineInk
            ? fillColor.mul(compositeFill).add(outlineInk)
            : fillColor.mul(compositeFill)
        const rgbSum = shadow ? baseRgb.add(colorUniform(shadow.color).mul(shadowAlpha)) : baseRgb
        const rgb = rgbSum.div(max(alpha, 1e-6))
        const effectsPaint = vec4(
          (vec3(0).bypass(effectsStack) as unknown as Node<'vec3'>).add(rgb),
          flood && rest ? alpha.div(flood.select(1, rest)) : alpha,
        )
        this.applyCoverage(
          float(0),
          shadowCastCoverage,
          this.shadowCutoff,
          effectsPaint,
          isFlood || !!tone,
        )
      } else {
        const p = buildRampParams(false, true)
        const coverage = p.fc!(p.iu!)
        const beauty = tone ? p.ik!(coverage.toConst()) : coverage
        const shadowFill = castShadow
          ? distanceCoverage(uvVarying, p.cr!, inBand, p.sp, false)
          : float(0)
        this.applyCoverage(beauty, shadowFill, this.shadowCutoff, undefined, !!tone)
      }
    }
    if (staticCleanBase) {
      this.#bf = () => {
        initVertexNodes()
        this.ensureBaseGraph()
        buildRest()
      }
      for (const key of LAZY_NODE_KEYS) {
        Object.defineProperty(this, key, {
          configurable: true,
          enumerable: false,
          get: () => {
            this.#ef()
            return (this as unknown as Record<string, unknown>)[key]
          },
          set: (v: unknown) => {
            this.#ef()
            ;(this as unknown as Record<string, unknown>)[key] = v
          },
        })
      }
    } else {
      buildRest()
    }
  }
}
