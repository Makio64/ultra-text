import { Node, type NodeBuilder } from 'three/webgpu'
import {
  cameraProjectionMatrix,
  float,
  max,
  modelViewMatrix,
  vec2,
  vec3,
  viewportSize,
  wgsl,
} from 'three/tsl'

import type { GlyphVertexExtension, SharedMvpColumns } from '../text/GlyphTextMaterial.js'
import { windfoilKernelSkirt, type WindfoilDilation } from '../windfoil/skirt.js'
import type { SlugStorage } from '../windfoil/storage.js'
import type { WindfoilStorage } from '../windfoil/WindfoilMaterial.js'

const MVP_COLUMNS_KEY = Symbol.for('ultraTextMvpColumns')

export interface SlugVertexClip {
  readonly clip0: Node<'vec4'>
  readonly colX: Node<'vec4'>
  readonly colY: Node<'vec4'>
  readonly offset: Node<'vec2'>
}

const VERTEX_DILATED_WGSL =
  'fn slug_vertex_dilated(cx:vec4f,cy:vec4f,cl:vec4f,vp:vec2f,q:vec2f,sk:f32,em:f32,lw:vec3f)->vec3f{' +
  'let sw=max(cl.w,1e-6);' +
  'let sx=(cx.xy*sw-cl.xy*cx.w)*vp;' +
  'let sy=(cy.xy*sw-cl.xy*cy.w)*vp;' +
  'let dt=fma(sx.x,sy.y,-sx.y*sy.x);' +
  'let ad=max(abs(dt),1e-20);' +
  'let tw=2.0*sw*sw;' +
  'let ln=vec2f(length(sy),length(sx));' +
  'let ep=(em*ad)/max(tw*max(ln.x,ln.y),1e-20);' +
  'let sg=select(-1.0,min(ep*lw.x,lw.y),ep<=lw.z-0.5);' +
  'let am=max(sg,0.0);' +
  'let sa=select(-am,am,dt>=0.0);' +
  'let u=(fma(q,vec2f(2.0),vec2f(-1.0))*ln*(sk+am)+vec2f(-sy.x,sx.x)*sa)*tw;' +
  'let ml=max(cl.w,0.0)/max(fma(-u.x,cx.w,fma(-u.y,cy.w,ad*cl.w)),ad*sw*0.0625);' +
  'return vec3f(u*ml,sg);}'

const PM_TAIL =
  'let l=max(vec2f(fma(dx.x,dx.x,dy.x*dy.x),fma(dx.y,dx.y,dy.y*dy.y)),vec2f(1e-18));' +
  'let v=inverseSqrt(l);return vec4f(l*(v*0.5),v);}'

const PIXEL_METRICS_AUTO_WGSL =
  'fn slug_pixel_metrics_auto(p:vec2f)->vec4f{let dx=dpdx(p);let dy=dpdy(p);' + PM_TAIL
const PIXEL_METRICS_WGSL =
  'fn slug_pixel_metrics(p:vec2f,dy:vec2f)->vec4f{let dx=dpdx(p);' + PM_TAIL

// Reuse each declaration within a build. Three's code node registers it with the
// shader stage on both r187 and r188, which split allocation from inclusion.
const codeNodes = perBuilder((): Record<string, ReturnType<typeof wgsl>> => ({}))

class WgslCallNode extends Node {
  static readonly type = 'UltraSlugWgslCallNode'
  readonly #c: string
  readonly #fn: string
  readonly #a: readonly Node[]
  readonly #n: number

  constructor(
    nodeType: string,
    code: string,
    fnName: string,
    args: readonly Node[],
    bufs?: readonly Node[],
  ) {
    super(nodeType)
    this.#c = code
    this.#fn = fnName
    this.#n = args.length
    this.#a = bufs ? [...args, ...bufs] : args
  }

  override setup(builder: NodeBuilder): null {
    const p = (
      builder as unknown as { getNodeProperties(n: Node): Record<number, Node> }
    ).getNodeProperties(this)
    for (let i = 0; i < this.#a.length; i++) p[i] = this.#a[i]!
    return null
  }

  override generate(builder: NodeBuilder): string {
    const b = builder as unknown as {
      getNodeProperties(n: Node): Record<number, { build(b: NodeBuilder): string }>
    }
    const p = b.getNodeProperties(this)
    for (let i = this.#n; i < this.#a.length; i++) p[i]!.build(builder)
    const code = (codeNodes(builder)[this.#fn] ??= wgsl(this.#c))
    code.build(builder, 'void')
    const out: string[] = []
    for (let i = 0; i < this.#n; i++) out.push(p[i]!.build(builder))
    return `${this.#fn}(${out.join(',')})`
  }
}

export function slugVertexExtension(
  bounds: Node<'vec4'>,
  glyphPosition: Node<'vec2'> | { assign(pos: Node<'vec2'>, dilation: Node<'float'>): void },
  dilation?: WindfoilDilation,
  onClip?: (clip: SlugVertexClip) => void,
): GlyphVertexExtension {
  const mv = modelViewMatrix as unknown as Node<'mat4'> & { element(i: number): Node<'vec4'> }
  return (quad, rect, position, depth, motionScale, _fillUv, builder) => {
    const shared = (
      builder as (NodeBuilder & Record<symbol, SharedMvpColumns | undefined>) | undefined
    )?.[MVP_COLUMNS_KEY]
    const colX = shared ? shared.colX : cameraProjectionMatrix.mul(mv.element(0)).toConst()
    const colY = shared ? shared.colY : cameraProjectionMatrix.mul(mv.element(1)).toConst()
    const colZW = shared
      ? shared.colZW
      : cameraProjectionMatrix.mul(mv.element(2).mul(depth).add(mv.element(3)))
    const clip0 = colX.mul(position.x).add(colY.mul(position.y)).add(colZW).toConst()
    const boundsSize = bounds.zw.sub(bounds.xy)
    const rectSize = rect.zw.sub(rect.xy).max(vec2(1e-6))
    const localSize =
      (motionScale as { value?: unknown }).value === 1
        ? rectSize
        : rectSize.mul(max(motionScale, 1e-4))
    const out = (
      new WgslCallNode('vec3', VERTEX_DILATED_WGSL, 'slug_vertex_dilated', [
        colX,
        colY,
        clip0,
        viewportSize,
        quad,
        windfoilKernelSkirt(),
        dilation ? dilation.em : float(0),
        dilation ? dilation.law : vec3(-1, 0, 0),
      ]) as unknown as Node<'vec3'>
    ).toConst()
    const local = out.xy.toConst()
    onClip?.({ clip0, colX, colY, offset: local })
    const gPos = bounds.xy.add(boundsSize.mul(quad.add(local.div(localSize))))
    if (typeof glyphPosition === 'object' && !('isNode' in glyphPosition)) {
      glyphPosition.assign(gPos, out.z)
    } else {
      if (dilation) dilation.amount.assign(out.z)
      glyphPosition.assign(gPos)
    }
    return position.add(local)
  }
}

const PACK_BANDS_WGSL =
  'fn slug_pack_bands(b:vec2f)->vec4<u32>{let r=u32(b.x);let c=u32(b.y);let h=max(c&255u,1u);let v=max(c>>8u,1u);' +
  'return vec4<u32>(r|((h-1u)<<24u),(r+h)|((v-1u)<<24u),bitcast<u32>(16.0/f32(h)),bitcast<u32>(16.0/f32(v)));}'

export function slugPackBands(bandXY: Node<'vec2'>): Node<'uvec4'> {
  return new WgslCallNode('uvec4', PACK_BANDS_WGSL, 'slug_pack_bands', [
    bandXY,
  ]) as unknown as Node<'uvec4'>
}

export function slugPixelMetrics(glyphPosition: Node<'vec2'>, dy?: Node<'vec2'>): Node<'vec4'> {
  return new WgslCallNode(
    'vec4',
    dy ? PIXEL_METRICS_WGSL : PIXEL_METRICS_AUTO_WGSL,
    dy ? 'slug_pixel_metrics' : 'slug_pixel_metrics_auto',
    dy ? [glyphPosition, dy] : [glyphPosition],
  ) as unknown as Node<'vec4'>
}

const Q_T = 'let t=d1/fma(s,sqrt(max(fma(-a.y,d1,b.y*b.y),1e-24)),b.y);'
const QUAD_SOLVE_TAIL = `let b=c1-c2;let a = (c3 - c2) + b;${Q_T}`
const SIGN_F32 = 'bitcast<f32>((u1&0x80000000u)|0x3f800000u)'
const Q_X = 'fma(fma(a.x, t, -2.0 * b.x), t, c1.x'
const L_X = 'fma(c3.x-c1.x,d1/(d1-d3),c1.x'

function buildCoverageCode(curvesName: string, rowsName: string, isVec2: boolean) {
  const cv = `${curvesName}.value`
  const rw = `${rowsName}.value`
  const hdr = isVec2
    ? 'let st=p>>14u;let cb=st+(n<<1u);'
    : 'let st=p>>15u;let cb=st+n;let ln=(p&0x4000u)!=0u;'
  const loadEnds = isVec2
    ? `let k=st+(i<<1u);let c1=${cv}[k];let c3=${cv}[k+1u];`
    : `let q=${cv}[st+i];let c1=q.xy;let c3=q.zw;`
  const loadC2 = isVec2
    ? `let c2=${cv}[cb+i];`
    : `let cp=${cv}[cb+(i>>1u)];let c2=select(cp.xy,cp.zw,(i&1u)!=0u);`
  const uAcc = 'let u = saturate(rx * invDiam);cw.x+=s*u;cw.y=max(cw.y,fma(-u,u,u));'
  const qRx = `rx = ${Q_X} - xLo);`
  const solve = isVec2
    ? `${loadC2}${QUAD_SOLVE_TAIL}var rx:f32;${qRx}${uAcc}`
    : `var rx:f32;if(ln){rx=${L_X}-xLo);}else{${loadC2}${QUAD_SOLVE_TAIL}${qRx}}${uAcc}`
  const dCross = (y: string) => `let d1=c1.y-${y};let d3=c3.y-${y};let u1=bitcast<u32>(d1);`
  const bandPr = (bv: string, mx: string, bd: string, p: string) =>
    `let bi=u32(clamp(${bv},0.0,${mx}));let ${p}=${rw}[(${bd}&0xffffffu)+bi];`

  const gather = (withTouched: boolean): string =>
    `var cw=vec2f(0.0);${withTouched ? 'var tc=0.0;' : ''}let n=p&63u;${hdr}` +
    `let xLo=rc.x-hx;let xh=rc.x+hx;for(var i=0u;i<n;i++){${loadEnds}` +
    `if(max(c1.x,c3.x)<=xLo){break;}${dCross('rc.y')}` +
    `let ht=(u1^bitcast<u32>(d3))>=0x80000000u;` +
    `if(min(c1.x,c3.x)>=xh){if(ht){cw.x+=${SIGN_F32};}continue;}` +
    `if(!ht){${withTouched ? 'tc=select(tc,1.0,min(abs(d1),abs(d3))<=hy);' : ''}continue;}` +
    `let s=${SIGN_F32};${withTouched ? 'tc=1.0;' : ''}` +
    `${solve}}${withTouched ? 'return vec3f(cw,tc);' : 'return cw;'}`

  const gatherH = `fn slug_gather_band(p:u32,rc:vec2f,hx:f32,invDiam:f32,hy:f32)->vec3f{${gather(true)}}`
  const gatherV = `fn slug_gather_band_v(p:u32,rc:vec2f,hx:f32,invDiam:f32)->vec2f{${gather(false)}}`
  const face =
    `fn slug_evaluate_face(bt:vec4f,bd:vec4<u32>,ct:vec2f,mt:vec4f)->f32{` +
    `let bh=fma(ct.y,bt.y,bt.z);let bv=fma(-ct.x,bt.x,bt.w);let hb=fma(mt.yx,bt.yx,vec2f(1e-4));` +
    `var cv=0.0;var xc=vec2f(0.0);var sv=false;let mh=f32(bd.x>>24u);let mv=f32(bd.y>>24u);` +
    `if(bh<-hb.x||bh>mh+1.0+hb.x||bv<-hb.y||bv>mv+1.0+hb.y){return 0.0;}` +
    `if(bh>=-1e-4&&bh<=mh+1.0001){${bandPr('bh', 'mh', 'bd.x', 'pr')}` +
    `let ea=abs((bh-f32(bi))-0.5)<=0.5-hb.x;let s16=bitcast<f32>(bd.w);` +
    `if((pr&63u)!=0u&&fma(hb.y-bv,s16,16.0)>f32((pr>>6u)&15u)&&(bv+hb.y)*s16>f32((pr>>10u)&15u)){` +
    `let r=slug_gather_band(pr,ct,mt.x,mt.z,mt.y);xc=r.xy;sv=ea&&r.z==0.0&&(pr&63u)<63u;}else if(ea){sv=true;}}` +
    `if(sv){cv=min(abs(xc.x), 1.0);}else{var yc=vec2f(0.0);` +
    `if(bv>=-1e-4&&bv<=mv+1.0001){${bandPr('bv', 'mv', 'bd.y', 'pr')}` +
    `let s16=bitcast<f32>(bd.z);` +
    `if((pr&63u)!=0u&&(bh+hb.x)*s16>f32((pr>>6u)&15u)&&fma(hb.x-bh,s16,16.0)>f32((pr>>10u)&15u)){` +
    `yc=slug_gather_band_v(pr,vec2f(ct.y,-ct.x),mt.y,mt.w);}}` +
    // Reliability is u(1-u), at most 1/4. Blend across a quarter of that
    // interval so nearly tied intersections cross over smoothly without a divide.
    // With no partial intersection, keep the common interior of the two rays.
    `if(xc.x!=0.0||yc.x!=0.0){let ax=abs(xc.x);let ay=abs(yc.x);` +
    `let w=saturate(fma(xc.y-yc.y,16.0,0.5));` +
    `cv=saturate(select(min(ax,ay),mix(ay,ax,w),max(xc.y,yc.y)>0.0));}}return cv;}`

  const shQuad = `${loadC2}${QUAD_SOLVE_TAIL}cv+=select(0.0,s,${Q_X})>ct.x);`
  const shSolve = isVec2 ? shQuad : `if(ln){cv+=select(0.0,s,${L_X})>ct.x);}else{${shQuad}}`
  const shadow =
    `fn slug_evaluate_shadow(bt:vec4f,bd:vec4<u32>,ct:vec2f)->f32{var cv=0.0;let bf=fma(ct.y,bt.y,bt.z);let mh=f32(bd.x>>24u);` +
    `if(bf>=-1e-4&&bf<=mh+1.0001){${bandPr('bf', 'mh', 'bd.x', 'p')}` +
    `let vx=fma(-ct.x,bt.x,bt.w);let s16=bitcast<f32>(bd.w);` +
    `if((p&63u)!=0u&&fma(1e-4-vx,s16,16.0)>f32((p>>6u)&15u)&&(vx+1e-4)*s16>f32((p>>10u)&15u)){` +
    `let n=p&63u;${hdr}for(var i=0u;i<n;i++){${loadEnds}if(max(c1.x,c3.x)<=ct.x){break;}` +
    `${dCross('ct.y')}if((u1^bitcast<u32>(d3))<0x80000000u){continue;}` +
    `let s=${SIGN_F32};if(min(c1.x,c3.x)>ct.x){cv+=s;continue;}${shSolve}}}}return min(abs(cv),1.0);}`

  return { face: `${gatherH}\n${gatherV}\n${face}`, shadow }
}

/** One value per NodeBuilder build, made on first use and never shared across passes or builders. */
export function perBuilder<T extends object>(
  make: (builder: NodeBuilder) => T,
): (builder: NodeBuilder) => T {
  const values = new WeakMap<NodeBuilder, T>()
  return (builder) => {
    let value = values.get(builder)
    if (!value) values.set(builder, (value = make(builder)))
    return value
  }
}

type CoverageCode = ReturnType<typeof buildCoverageCode>
const defaultCode: [CoverageCode | null, CoverageCode | null] = [null, null]

/**
 * Dual-ray Slug coverage evaluator over per-band clipped monotone quadratic pieces,
 * emitted directly into WGSL without `WGSLNodeParser` AST overhead.
 */
export function createSlugCoverage(
  storage: Pick<SlugStorage | WindfoilStorage, 'curves' | 'rows'>,
) {
  const { curves, rows } = storage
  const isVec2 =
    (curves as { readonly bufferType?: string; readonly nodeType?: string }).bufferType ===
      'vec2' || (curves as { readonly nodeType?: string }).nodeType === 'vec2'
  const curvesName = curves.name || (curves.setName('ultraWindfoilCurves'), 'ultraWindfoilCurves')
  const rowsName = rows.name || (rows.setName('ultraWindfoilRows'), 'ultraWindfoilRows')
  const w =
    curvesName === 'ultraWindfoilCurves' && rowsName === 'ultraWindfoilRows'
      ? (defaultCode[isVec2 ? 1 : 0] ??= buildCoverageCode(curvesName, rowsName, isVec2))
      : buildCoverageCode(curvesName, rowsName, isVec2)
  const bufs = [rows, curves] as const

  const evaluateFace = (
    bt: Node<'vec4'>,
    bd: Node<'uvec4'>,
    ct: Node<'vec2'>,
    mt: Node<'vec4'>,
  ): Node<'float'> =>
    new WgslCallNode(
      'float',
      w.face,
      'slug_evaluate_face',
      [bt, bd, ct, mt],
      bufs,
    ) as unknown as Node<'float'>

  const evaluateShadow = (bt: Node<'vec4'>, bd: Node<'uvec4'>, ct: Node<'vec2'>): Node<'float'> =>
    new WgslCallNode(
      'float',
      w.shadow,
      'slug_evaluate_shadow',
      [bt, bd, ct],
      bufs,
    ) as unknown as Node<'float'>

  return { evaluateFace, evaluateShadow }
}
