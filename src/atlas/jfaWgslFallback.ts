import { buildTier1JfaWgsl, jfaHeaderWgsl, wgslHorizScan } from './jfaWgslCore.js'

export function buildTiledWideWgsl(wgSize: 8 | 16): string {
  const R = 17
  const wg = `${wgSize},${wgSize}`
  const th = wgSize * wgSize
  const maxSw = wgSize + 2 * R
  const maxAw = wgSize + 2 * (R + 1)
  const bufSize = Math.max(((maxAw + 3) >> 2) * maxAw, wgSize * maxSw)
  const vertArm = (op: '-' | '+') => {
    const v = op === '-' ? 'rU' : 'rD'
    return `let ${v}=wb32[u32((ty+r${op}k)*${wgSize}+tx)];if((${v}|1u)!=U1){let v=up(${v});let vy=v.y${op}k*128;let d2=u32(v.x*v.x+vy*vy);if(d2<bd){bd=d2;}}`
  }
  return (
    `var<workgroup> wb32:array<u32,${bufSize}>;var<workgroup> ws32:array<u32,${maxSw * maxSw}>;` +
    `var<workgroup> tf32:atomic<u32>;var<workgroup> tu32:u32;` +
    `var<workgroup> rh32:array<atomic<u32>,2>;var<workgroup> rm32:vec2u;\n` +
    `fn rw32(lx:i32,ly:i32,aw:i32)->u32{return(wb32[u32(ly*aw+(lx>>2))]>>(u32(lx&3)*8u))&0xffu;}\n` +
    `@compute @workgroup_size(${wg}) fn tiledStoreWideMain(@builtin(global_invocation_id) id:vec3u,@builtin(workgroup_id) wid:vec3u,@builtin(local_invocation_id) lid3:vec3u,@builtin(local_invocation_index) lid:u32){\n` +
    `let wi=pm.w;let hi=pm.h;let w=u32(wi);let h=u32(hi);` +
    `let r=clamp(pm.s,1,${R});let pad=r+1;let sw=${wgSize}+2*r;let aw=${wgSize}+2*pad;let aww=(aw+3)>>2;` +
    `let bx=i32(wid.x)*${wgSize};let by=i32(wid.y)*${wgSize};var lf=0u;` +
    `for(var i=lid;i<u32(aww*aw);i+=${th}u){` +
    `let ly=i32(i)/aww;let lx=(i32(i)%aww)*4;let gy=by+ly-pad;let cy=clamp(gy,0,hi-1);` +
    `let inY=u32(gy)<h&&ly>=1&&ly<aw-1;var pkd=0u;` +
    `for(var k=0;k<4;k++){let ax=lx+k;if(ax<aw){let gx=bx+ax-pad;let a=ra(clamp(gx,0,wi-1),cy);` +
    `pkd|=a<<(u32(k)*8u);if(inY&&ax>=1&&ax<aw-1&&u32(gx)<w){lf|=select(2u,1u,a>=128u);}}}` +
    `wb32[i]=pkd;}` +
    `if(lf!=0u){atomicOr(&tf32,lf);}workgroupBarrier();` +
    `if(lid==0u){tu32=atomicLoad(&tf32);}let fl=workgroupUniformLoad(&tu32);` +
    `if(fl!=3u){if(id.x<w&&id.y<h){textureStore(oa,vec2i(id.xy),vec4f(select(0.0,1.0,fl==1u),0.0,0.0,1.0));}return;}` +
    `var r0m=0u;var r1m=0u;` +
    `for(var i=lid;i<u32(sw*sw);i+=${th}u){` +
    `let sx=i32(i)%sw;let sy=i32(i)/sw;let gx=bx+sx-r;let gy=by+sy-r;` +
    `if(u32(gx)>=w||u32(gy)>=h){ws32[i]=U0;continue;}` +
    `let ax=sx+1;let ay=sy+1;let u=rw32(ax,ay,aww);if(u==0u){ws32[i]=U0;continue;}` +
    `let sd=mkSeed(u,rw32(ax-1,ay-1,aww),rw32(ax,ay-1,aww),rw32(ax+1,ay-1,aww),` +
    `rw32(ax-1,ay,aww),rw32(ax+1,ay,aww),rw32(ax-1,ay+1,aww),rw32(ax,ay+1,aww),rw32(ax+1,ay+1,aww));` +
    `ws32[i]=sd;if((sd|1u)!=U1){let b=1u<<(u32(sy)&31u);if(sy<32){r0m|=b;}else{r1m|=b;}}}` +
    `if(r0m!=0u){atomicOr(&rh32[0],r0m);}if(r1m!=0u){atomicOr(&rh32[1],r1m);}workgroupBarrier();` +
    `if(lid==0u){rm32=vec2u(atomicLoad(&rh32[0]),atomicLoad(&rh32[1]));}let rm=workgroupUniformLoad(&rm32);` +
    `for(var i=lid;i<u32(${wgSize}*sw);i+=${th}u){` +
    `let tx=i32(i)%${wgSize};let sy=i32(i)/${wgSize};` +
    `if((select(rm.y,rm.x,sy<32)&(1u<<(u32(sy)&31u)))==0u){wb32[i]=U0;continue;}` +
    `let rb=sy*sw;let cx=tx+r;` +
    wgslHorizScan('ws32', 'rb+cx', 'false', 'U0') +
    `wb32[i]=best;}workgroupBarrier();` +
    `if(id.x<w&&id.y<h){` +
    `let tx=i32(lid3.x);let ty=i32(lid3.y);let ins=(ws32[u32((ty+r)*sw+tx+r)]&1u)!=0u;var bd=0xffffffffu;` +
    `let c=wb32[u32((ty+r)*${wgSize}+tx)];if((c|1u)!=U1){let v=up(c);bd=u32(v.x*v.x+v.y*v.y);}` +
    `for(var k=1;k<=r;k++){let lb=k*128-80;if(u32(lb*lb)>=bd){break;}${vertArm('-')}${vertArm('+')}}` +
    `textureStore(oa,vec2i(id.xy),vec4f(ed(bd,ins),0.0,0.0,1.0));}}\n`
  )
}

export function buildFallbackJfaWgsl(
  workgroupSize: 8 | 16,
  directStore: boolean,
  includeTiled = true,
  includeWideTiled = includeTiled,
): string {
  if (directStore) {
    return buildTier1JfaWgsl(
      workgroupSize,
      includeTiled,
      includeTiled && includeWideTiled ? buildTiledWideWgsl(workgroupSize) : '',
    )
  }
  return (
    jfaHeaderWgsl(false) +
    `@vertex fn fullscreenVert(@builtin(vertex_index) vid:u32)->@builtin(position) vec4f{` +
    `let x=f32((vid<<1u)&2u);let y=f32(vid&2u);return vec4f(x*2.0-1.0,1.0-y*2.0,0.0,1.0);}\n` +
    `@fragment fn resolveFrag(@builtin(position) pos:vec4f)->@location(0) vec4f{` +
    `let px=vec2i(pos.xy);return vec4f(sv(px.x,px.y,pm.w,pm.h,pm.s),0.0,0.0,1.0);}`
  )
}

export type FallbackWgslBuilder = typeof buildFallbackJfaWgsl

/** @internal Default compatibility-mode (`8×8`, Core WebGPU 1.0) WGSL atlas shader. */
export const JFA_WGSL = /* @__PURE__ */ buildFallbackJfaWgsl(8, false)
