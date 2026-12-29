const wgslSeedCell = (src: string, dst: string, s: number, onSeed: string): string =>
  `let ai=(sy+1)*${s}+sx+1;let u=${src}[ai];if(u==0u){${dst}[i]=U0;continue;}` +
  `let n0=${src}[ai-${s + 1}];let n1=${src}[ai-${s}];let n2=${src}[ai-${s - 1}];` +
  `let n3=${src}[ai-1];let n5=${src}[ai+1];` +
  `let n6=${src}[ai+${s - 1}];let n7=${src}[ai+${s}];let n8=${src}[ai+${s + 1}];` +
  `if(u>=128u){if(((n0&n1&n2&n3&n5&n6&n7&n8)&128u)!=0u){${dst}[i]=U1;continue;}}` +
  `else if(((n0|n1|n2|n3|n5|n6|n7|n8)&128u)==0u){${dst}[i]=U0;continue;}` +
  `let sd=mkSeed(u,n0,n1,n2,n3,n5,n6,n7,n8);${dst}[i]=sd;if((sd|1u)!=U1){${onSeed}}`

const horizArm = (arr: string, idx: string, op: '-' | '+', ins: string): string => {
  const v = op === '-' ? 'rL' : 'rR'
  return `let ${v}=${arr}[u32(${idx}${op}k)];if((${v}|1u)!=U1){let s=up(${v});let vx=s.x${op}k*128;let d2=vx*vx+s.y*s.y;if(d2<bd){bd=d2;best=pk(vx,s.y,${ins});}}`
}

const wgslHorizScan = (arr: string, idx: string, ins: string, init: string): string =>
  `let c=${arr}[u32(${idx})];var bd=0x7fffffff;var best=${init};` +
  `if((c|1u)!=U1){let s=up(c);bd=s.x*s.x+s.y*s.y;best=pk(s.x,s.y,${ins});}` +
  `for(var k=1;k<=r;k++){let lb=k*128-80;if(lb*lb>=bd){break;}` +
  `${horizArm(arr, idx, '-', ins)}${horizArm(arr, idx, '+', ins)}}`

const wgslVertStep = (arr: string, shift: string, op: '-' | '+', d: string): string =>
  `let v=up(${arr}[(u32(cy${op}${d})<<${shift})+tx]);let vy=v.y${op}${d}*128;let d2=u32(v.x*v.x+vy*vy);if(d2<bd){bd=d2;}`

const wgslVertBitmask = (
  arr: string,
  shift: string,
  um: string,
  dm: string,
  umPrefix: string,
  coord: string,
): string =>
  `var bd=0xffffffffu;if((c|1u)!=U1){let v=up(c);bd=u32(v.x*v.x+v.y*v.y);}` +
  `${umPrefix}var um=${um};` +
  `while(um!=0u){let b=firstLeadingBit(um);let k=r-i32(b);let lb=k*128-80;if(u32(lb*lb)>=bd){break;}${wgslVertStep(arr, shift, '-', 'k')}um^=1u<<b;}` +
  `var dm=${dm};` +
  `while(dm!=0u){let dy=i32(firstTrailingBit(dm))+1;let lb=dy*128-80;if(u32(lb*lb)>=bd){break;}${wgslVertStep(arr, shift, '+', 'dy')}dm&=dm-1u;}` +
  `textureStore(oa,${coord},vec4f(ed(bd,ins),0.0,0.0,1.0));`

const SEED_MATH_WGSL =
  `const U0:u32=0x7ffffffeu;const U1:u32=0x7fffffffu;const SQ2:f32=1.41421356;\n` +
  // Coverage is the red of the one-channel upload (see `uploadSliceTexture`).
  `fn ra(x:i32,y:i32)->u32{return u32(fma(textureLoad(rt,vec2i(x,y),0).r,255.0,0.5));}\n` +
  `fn pk(qx:i32,qy:i32,ins:bool)->u32{return(u32(qy)<<16u)|((u32(qx)&0x7fffu)<<1u)|select(0u,1u,ins);}\n` +
  // The x of a seed is sign-extended with mask, xor and subtract, never with `(s<<16u)>>17u`:
  // Mali-G715 (Pixel 8, Chrome 152) compiles that shift pair to 0, which made every bake wrong.
  `fn up(v:u32)->vec2i{let s=bitcast<i32>(v);return vec2i((((s>>1u)&0x7fff)^0x4000)-0x4000,s>>16u);}\n`

const SEED_FN_WGSL =
  `fn gs(a:f32,gx:f32,gy:f32)->f32{var ax=abs(gx);var ay=abs(gy);let l=length(vec2f(ax,ay));` +
  `if(l<1e-6){return 0.5-a;}ax/=l;ay/=l;if(ax<ay){let t=ax;ax=ay;ay=t;}let a1=0.5*ay/ax;` +
  `if(a<a1){return 0.5*(ax+ay)-sqrt(max(0.0,2.0*ax*ay*a));}` +
  `if(a<1.0-a1){return(0.5-a)*ax;}return -0.5*(ax+ay)+sqrt(max(0.0,2.0*ax*ay*(1.0-a)));}\n` +
  `fn mkSeed(u:u32,u00:u32,u10:u32,u20:u32,u01:u32,u21:u32,u02:u32,u12:u32,u22:u32)->u32{` +
  `if(u==0u){return U0;}let ins=u>=128u;` +
  `let aa=(((u00+1u)|(u10+1u)|(u20+1u)|(u01+1u)|(u21+1u)|(u02+1u)|(u12+1u)|(u22+1u))&0xfeu)!=0u;` +
  `let h0=((u00&u10&u20&u01&u21&u02&u12&u22)&128u)==0u;` +
  `let gx=f32(i32(u20)-i32(u00)+i32(u22)-i32(u02))+SQ2*f32(i32(u21)-i32(u01));` +
  `let gy=f32(i32(u02)-i32(u00)+i32(u22)-i32(u20))+SQ2*f32(i32(u12)-i32(u10));` +
  `let l=length(vec2f(gx,gy));` +
  `if(u==255u){if(!h0||aa){return U1;}if(l<1e-6){return pk(0,0,true);}let s=-64.0/l;return pk(i32(round(gx*s)),i32(round(gy*s)),true);}` +
  `let h1=((u00|u10|u20|u01|u21|u02|u12|u22)&128u)!=0u;` +
  `if(select(!h1,!h0,ins)){return select(U0,U1,ins);}` +
  `if(l>=102.0){let s=(gs(f32(u)*(1.0/255.0),gx,gy)*128.0)/l;return pk(i32(round(gx*s)),i32(round(gy*s)),ins);}` +
  `if(ins&&!aa){return pk(0,0,true);}return select(U0,U1,ins);}\n`

/** The bindings and the seed maths of one module. `extra` are the uniform's fields past `r`. */
const headWgsl = (u: string, extra: string, buffers: boolean, directStore: boolean): string =>
  `struct P{w:i32,h:i32,s:i32,r:f32${extra}}\n` +
  `@group(0) @binding(0) var<uniform> ${u}:P;\n` +
  `@group(0) @binding(1) var rt:texture_2d<f32>;\n` +
  (buffers
    ? `@group(0) @binding(1) var<storage,read> si:array<u32>;\n` +
      `@group(0) @binding(2) var<storage,read_write> so:array<u32>;\n`
    : '') +
  (directStore ? '@group(0) @binding(2) var oa:texture_storage_2d<r8unorm, write>;\n' : '') +
  SEED_MATH_WGSL +
  `fn ed(d:u32,ins:bool)->f32{return select(clamp(fma(sqrt(f32(d)),${u}.r*select(-0.0078125,0.0078125,ins),0.5),0.0,1.0),select(0.0,1.0,ins),d==0xffffffffu);}\n` +
  SEED_FN_WGSL

const SEP_HORIZ_WGSL =
  `var<workgroup> rs:array<u32,196>;var<workgroup> rtf:atomic<u32>;var<workgroup> rtu:u32;\n` +
  `@compute @workgroup_size(64,1) fn sepHorizMain(@builtin(workgroup_id) wid:vec3u,@builtin(local_invocation_index) lid:u32){\n` +
  `let wi=pm.w;let hi=pm.h;let w=u32(wi);let h=u32(hi);let y=i32(wid.y)+pm.y;if(u32(y)>=h){return;}` +
  `let r=clamp(pm.s,1,65);let bx=i32(wid.x)*64;let sw=u32(64+2*r);let ym=max(0,y-1);let yp=min(hi-1,y+1);var lf=0u;` +
  `for(var i=lid;i<sw;i+=64u){let gx=bx+i32(i)-r;if(u32(gx)>=w){rs[i]=U0;continue;}` +
  `let u=ra(gx,y);if(u==0u){rs[i]=U0;continue;}let xm=max(0,gx-1);let xp=min(wi-1,gx+1);` +
  `let sd=mkSeed(u,ra(xm,ym),ra(gx,ym),ra(xp,ym),ra(xm,y),ra(xp,y),ra(xm,yp),ra(gx,yp),ra(xp,yp));` +
  `rs[i]=sd;if((sd|1u)!=U1){lf=1u;}}` +
  `if(lf!=0u){atomicOr(&rtf,lf);}workgroupBarrier();if(lid==0u){rtu=atomicLoad(&rtf);}let fl=workgroupUniformLoad(&rtu);` +
  `let gx=bx+i32(lid);if(u32(gx)>=w){return;}let ix=(u32(y)&pm.m)*w+u32(gx);let cx=i32(lid)+r;let ins=(rs[u32(cx)]&1u)!=0u;` +
  `if(fl==0u){so[ix]=select(U0,U1,ins);return;}` +
  wgslHorizScan('rs', 'cx', 'ins', 'select(U0,U1,ins)') +
  `so[ix]=best;}\n`

const SEP_VALUE_WGSL =
  `fn sa(x:i32,y:i32)->u32{return si[(u32(y)&pm.m)*u32(pm.w)+u32(x)];}\n` +
  `fn sv(x:i32,y:i32,wi:i32,hi:i32,r:i32)->f32{let c=sa(x,y);let ins=(c&1u)!=0u;var bd=0xffffffffu;` +
  `if((c|1u)!=U1){let v=up(c);bd=u32(v.x*v.x+v.y*v.y);}` +
  `for(var k=1;k<=r;k++){let lb=k*128-80;if(u32(lb*lb)>=bd){break;}` +
  `if(y>=k){let rU=sa(x,y-k);if((rU|1u)!=U1){let v=up(rU);let vy=v.y-k*128;let d2=u32(v.x*v.x+vy*vy);if(d2<bd){bd=d2;}}}` +
  `if(y+k<hi){let rD=sa(x,y+k);if((rD|1u)!=U1){let v=up(rD);let vy=v.y+k*128;let d2=u32(v.x*v.x+vy*vy);if(d2<bd){bd=d2;}}}` +
  `}return ed(bd,ins);}\n`

/** The second pass where compute cannot write `r8unorm`: one triangle, a scissor per band. */
const RESOLVE_WGSL =
  `@vertex fn fullscreenVert(@builtin(vertex_index) vid:u32)->@builtin(position) vec4f{` +
  `let x=f32((vid<<1u)&2u);let y=f32(vid&2u);return vec4f(x*2.0-1.0,1.0-y*2.0,0.0,1.0);}\n` +
  `@fragment fn resolveFrag(@builtin(position) pos:vec4f)->@location(0) vec4f{` +
  `let px=vec2i(pos.xy);return vec4f(sv(px.x,px.y,pm.w,pm.h,pm.s),0.0,0.0,1.0);}`

const WG_HEAD = 'let wi=pm.w;let hi=pm.h;let w=u32(wi);let h=u32(hi);'
const VERT_HEAD = `${WG_HEAD}let p=vec2i(id.xy)+vec2i(0,pm.v);`
const storeIns = (coord: string) =>
  `textureStore(oa,${coord},vec4f(select(0.0,1.0,ins),0.0,0.0,1.0));return;`

function wgslSepVertBody(
  arr: string,
  totExpr: string,
  padExpr: string,
  onFlag: string,
  maskInit: string,
  emptyCond: string,
  um: string,
  dm: string,
  bitmaskPrefix = '',
): string {
  return (
    `for(var i=lid;i<${totExpr};i+=256u){let tx=i32(i&15u);let sy=i32(i>>4u);let gx=bx+tx;let gy=by+sy-${padExpr};` +
    `if(u32(gx)<w&&u32(gy)<h){let v=si[(u32(gy)&pm.m)*w+u32(gx)];${arr}[i]=v;if((v|1u)!=U1){${onFlag}}}else{${arr}[i]=U0;}}` +
    `workgroupBarrier();if(id.x>=w||u32(p.y)>=h){return;}` +
    `let tx=lid3.x;let cy=i32(lid3.y)+${padExpr};let c=${arr}[(u32(cy)<<4u)+tx];let ins=(c&1u)!=0u;` +
    `${maskInit}if(${emptyCond}){${storeIns('p')}}` +
    wgslVertBitmask(arr, '4u', um, dm, bitmaskPrefix, 'p')
  )
}
function tiled12Wgsl(wgSize: 8 | 16, strip: boolean): string {
  const wg = `${wgSize},${wgSize}`
  const th = wgSize * wgSize
  const R = 7
  const pad = 8
  const sw = wgSize + 2 * R
  const aw = wgSize + 2 * pad
  const hc = wgSize * sw
  const lx = aw === 32 ? 'i&31u' : `i%${aw}u`
  const ly = aw === 32 ? 'i>>5u' : `i/${aw}u`
  const syS = sw === 30 ? 'i32((i*2185u)>>16u)' : `i32(i/${sw}u)`
  const txE = wgSize === 16 ? 'i&15u' : 'i&7u'
  const syE = wgSize === 16 ? 'i>>4u' : 'i>>3u'
  const ts = wgSize === 16 ? '4u' : '3u'
  const tiledArm = (dir: 'lm' | 'rm') => {
    const kv = dir === 'lm' ? 'k' : 'dx'
    const step =
      dir === 'lm'
        ? `let b=firstLeadingBit(lm);let k=r-i32(b);`
        : `let dx=i32(firstTrailingBit(rm))+1;`
    const sign = dir === 'lm' ? '-' : '+'
    const clr = dir === 'lm' ? 'lm^=1u<<b;' : 'rm&=rm-1u;'
    return (
      `for(var t=0;t<2&&${dir}!=0u;t++){${step}let lb=${kv}*128-80;if(lb*lb>=bd){break;}` +
      `let s=up(ws12[u32(rb+cx${sign}${kv})]);let vx=s.x${sign}${kv}*128;let d2=vx*vx+s.y*s.y;if(d2<bd){bd=d2;best=pk(vx,s.y,false);}${clr}}`
    )
  }
  const head = strip
    ? `let wi=pt.w;let hi=pt.h;let w=u32(wi);let h=u32(hi);let r=clamp(pt.s,1,${R});` +
      `let bx=pt.dx+i32(wid.x)*${wgSize};let by=pt.dy+i32(wid.y)*${wgSize};let p=vec2i(bx,by)+vec2i(lid3.xy);` +
      `let ox=max(0,pt.dx-8);let oy=max(0,pt.dy-8);var lf=0u;`
    : `${WG_HEAD}let r=clamp(pm.s,1,${R});` +
      `let bx=i32(wid.x)*${wgSize};let by=i32(wid.y)*${wgSize};var lf=0u;`
  const loadSample = strip
    ? `ra(clamp(bx+i32(${lx})-${pad},0,wi-1)-ox,clamp(by+i32(${ly})-${pad},0,hi-1)-oy)`
    : `ra(clamp(bx+i32(${lx})-${pad},0,wi-1),clamp(by+i32(${ly})-${pad},0,hi-1))`
  const inBounds = strip ? 'p.x<pt.ex&&p.y<pt.ey' : 'id.x<w&&id.y<h'
  const outCoord = strip ? 'p' : 'vec2i(id.xy)'
  return (
    `var<workgroup> wb12:array<u32,${aw * aw}>;var<workgroup> ws12:array<u32,${sw * sw}>;` +
    `var<workgroup> tf12:atomic<u32>;var<workgroup> tu12:u32;` +
    `var<workgroup> rs12:array<atomic<u32>,${sw}>;var<workgroup> cm12:array<atomic<u32>,${wgSize}>;\n` +
    `@compute @workgroup_size(${wg}) fn ${strip ? 'tiledStoreStripMain' : 'tiledStoreMain'}(` +
    (strip ? '' : '@builtin(global_invocation_id) id:vec3u,') +
    `@builtin(workgroup_id) wid:vec3u,@builtin(local_invocation_id) lid3:vec3u,@builtin(local_invocation_index) lid:u32){\n` +
    head +
    `for(var i=lid;i<${aw * aw}u;i+=${th}u){` +
    `let a=${loadSample};wb12[i]=a;lf|=select(2u,1u,a>=128u);}` +
    `if(lf!=0u){atomicOr(&tf12,lf);}workgroupBarrier();` +
    `if(lid==0u){tu12=atomicLoad(&tf12);}let fl=workgroupUniformLoad(&tu12);` +
    `if(fl!=3u){if(${inBounds}){textureStore(oa,${outCoord},vec4f(select(0.0,1.0,fl==1u),0.0,0.0,1.0));}return;}` +
    `for(var i=lid;i<${sw * sw}u;i+=${th}u){` +
    `let sy=${syS};let sx=i32(i)-sy*${sw};let gx=bx+sx-${R};let gy=by+sy-${R};` +
    `if(u32(gx)>=w||u32(gy)>=h){ws12[i]=U0;continue;}` +
    wgslSeedCell('wb12', 'ws12', aw, 'atomicOr(&rs12[u32(sy)],1u<<u32(sx));') +
    `}` +
    `workgroupBarrier();let ur=u32(r);` +
    `for(var i=lid;i<${hc}u;i+=${th}u){` +
    `let tx=i32(${txE});let sy=i32(${syE});let rm0=atomicLoad(&rs12[u32(sy)]);` +
    `if(rm0==0u){wb12[i]=U0;continue;}` +
    `let rb=sy*${sw};let cx=tx+${R};var bd=0x7fffffff;var best=U0;` +
    `if((rm0&(1u<<u32(cx)))!=0u){let s=up(ws12[u32(rb+cx)]);bd=s.x*s.x+s.y*s.y;best=pk(s.x,s.y,false);}` +
    `var lm=extractBits(rm0,u32(cx-r),ur);${tiledArm('lm')}` +
    `var rm=extractBits(rm0,u32(cx+1),ur);${tiledArm('rm')}` +
    `wb12[i]=best;if((best|1u)!=U1){atomicOr(&cm12[u32(tx)],1u<<u32(sy));}}` +
    `workgroupBarrier();` +
    `if(${inBounds}){let tx=lid3.x;let cy=i32(lid3.y)+${R};let ins=(ws12[u32(cy*${sw}+i32(tx)+${R})]&1u)!=0u;` +
    `let cm=atomicLoad(&cm12[tx]);if(cm==0u){${storeIns(outCoord)}}` +
    `let c=wb12[(u32(cy)<<${ts})+tx];` +
    wgslVertBitmask(
      'wb12',
      ts,
      'extractBits(cm,u32(cy-r),ur)',
      'extractBits(cm,u32(cy+1),ur)',
      '',
      outCoord,
    ) +
    `}}\n`
  )
}

/** The one-pass module for up to 12 px of range, over a whole atlas or one uploaded strip. */
export const buildTiledWgsl = (wgSize: 8 | 16, strip = false): string =>
  (strip
    ? headWgsl('pt', ',dx:i32,dy:i32,ex:i32,ey:i32', false, true)
    : headWgsl('pm', '', false, true)) + tiled12Wgsl(wgSize, strip)

const SEP_HORIZ12_WGSL =
  `var<workgroup> ha12:array<u32,480>;var<workgroup> hs12:array<u32,312>;var<workgroup> hf12:array<atomic<u32>,4>;\n` +
  `@compute @workgroup_size(64,4) fn sepHorizPx12(@builtin(workgroup_id) wid:vec3u,@builtin(local_invocation_id) lid3:vec3u,@builtin(local_invocation_index) lid:u32){\n` +
  `${WG_HEAD}let r=clamp(pm.s,1,7);let bx=i32(wid.x)*64;let by=i32(wid.y)*4+pm.y;` +
  `for(var i=lid;i<480u;i+=256u){let ly=i32(i)/80;ha12[i]=ra(clamp(bx+i32(i)-ly*80-8,0,wi-1),clamp(by+ly-1,0,hi-1));}` +
  `workgroupBarrier();` +
  `for(var i=lid;i<312u;i+=256u){let sy=i32(i)/78;let sx=i32(i)-sy*78;let gx=bx+sx-7;let gy=by+sy;` +
  `if(u32(gx)>=w||u32(gy)>=h){hs12[i]=U0;continue;}` +
  wgslSeedCell('ha12', 'hs12', 80, 'atomicOr(&hf12[u32(sy)],1u);') +
  `}` +
  `workgroupBarrier();` +
  `let lx=i32(lid3.x);let ly=i32(lid3.y);let gx=bx+lx;let gy=by+ly;if(u32(gx)>=w||u32(gy)>=h){return;}` +
  `let ix=(u32(gy)&pm.m)*w+u32(gx);let cx=lx+7;let rb=ly*78;let ins=(hs12[u32(rb+cx)]&1u)!=0u;` +
  `if(atomicLoad(&hf12[u32(ly)])==0u){so[ix]=select(U0,U1,ins);return;}` +
  wgslHorizScan('hs12', 'rb+cx', 'ins', 'select(U0,U1,ins)') +
  `so[ix]=best;}\n`

const SEP_VERT12_WGSL =
  `var<workgroup> vs12:array<u32,480>;var<workgroup> vf12:array<atomic<u32>,16>;\n` +
  `@compute @workgroup_size(16,16) fn sepVertPx12(@builtin(global_invocation_id) id:vec3u,@builtin(workgroup_id) wid:vec3u,@builtin(local_invocation_id) lid3:vec3u,@builtin(local_invocation_index) lid:u32){\n` +
  `${VERT_HEAD}let r=clamp(pm.s,1,7);let bx=i32(wid.x)*16;let by=i32(wid.y)*16+pm.v;` +
  wgslSepVertBody(
    'vs12',
    '480u',
    '7',
    'atomicOr(&vf12[u32(tx)],1u<<u32(sy));',
    'let cm=atomicLoad(&vf12[tx]);',
    'cm==0u',
    'extractBits(cm,u32(cy-r),ur)',
    'extractBits(cm,u32(cy+1),ur)',
    'let ur=u32(r);',
  ) +
  `}\n`

const SV_TAIL =
  `if(id.x>=w||u32(p.y)>=h){return;}` +
  `textureStore(oa,p,vec4f(sv(p.x,p.y,wi,hi,pm.s),0.0,0.0,1.0));}\n`

function sepVertStoreWgsl(workgroupSize: 8 | 16): string {
  if (workgroupSize !== 16) {
    return (
      `@compute @workgroup_size(${workgroupSize},${workgroupSize}) fn sepVertStoreMain(@builtin(global_invocation_id) id:vec3u){\n` +
      VERT_HEAD +
      SV_TAIL
    )
  }
  return (
    `var<workgroup> vs:array<u32,800>;var<workgroup> vf0:array<atomic<u32>,16>;var<workgroup> vf1:array<atomic<u32>,16>;\n` +
    `fn bm(m0:u32,m1:u32,lo:i32,r:i32)->u32{let ur=u32(r);` +
    `if(lo>=32){return extractBits(m1,u32(lo-32),ur);}` +
    `if(lo+r<=32){return extractBits(m0,u32(lo),ur);}` +
    `return(m0>>u32(lo))|(extractBits(m1,0u,u32(lo+r-32))<<u32(32-lo));}\n` +
    `@compute @workgroup_size(16,16) fn sepVertStoreMain(@builtin(global_invocation_id) id:vec3u,@builtin(workgroup_id) wid:vec3u,@builtin(local_invocation_id) lid3:vec3u,@builtin(local_invocation_index) lid:u32){\n` +
    `${VERT_HEAD}if(pm.s<=17){let r=max(pm.s,1);let rows=16+2*r;let tot=u32(rows<<4);let bx=i32(wid.x)*16;let by=i32(wid.y)*16+pm.v;` +
    wgslSepVertBody(
      'vs',
      'tot',
      'r',
      'if(sy<32){atomicOr(&vf0[u32(tx)],1u<<u32(sy));}else{atomicOr(&vf1[u32(tx)],1u<<u32(sy-32));}',
      'let m0=atomicLoad(&vf0[tx]);let m1=select(0u,atomicLoad(&vf1[tx]),rows>32);',
      '(m0|m1)==0u',
      'extractBits(m0,lid3.y,u32(r))',
      'bm(m0,m1,cy+1,r)',
    ) +
    `return;}` +
    SV_TAIL
  )
}

/**
 * The two-pass module: seeds along the rows into a ring of rows (`m` masks a row's place in it),
 * then distances along the columns. `y` and `v` are the first rows of a band's two passes.
 */
export const buildSepWgsl = (wgSize: 8 | 16, px12: boolean, directStore: boolean): string =>
  headWgsl('pm', ',y:i32,v:i32,m:u32', true, directStore) +
  (px12 ? SEP_HORIZ12_WGSL : SEP_HORIZ_WGSL) +
  (px12 && directStore
    ? SEP_VERT12_WGSL
    : SEP_VALUE_WGSL + (directStore ? sepVertStoreWgsl(wgSize) : RESOLVE_WGSL))
