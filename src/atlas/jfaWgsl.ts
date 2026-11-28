function buildTiled12Wgsl(wgSize: 8 | 16): string {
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
  return (
    `var<workgroup> wb12:array<u32,${aw * aw}>;var<workgroup> ws12:array<u32,${sw * sw}>;` +
    `var<workgroup> tf12:atomic<u32>;var<workgroup> tu12:u32;` +
    `var<workgroup> rs12:array<atomic<u32>,${sw}>;var<workgroup> cm12:array<atomic<u32>,${wgSize}>;\n` +
    `@compute @workgroup_size(${wg}) fn tiledStoreMain(@builtin(global_invocation_id) id:vec3u,@builtin(workgroup_id) wid:vec3u,@builtin(local_invocation_id) lid3:vec3u,@builtin(local_invocation_index) lid:u32){\n` +
    `let wi=pm.w;let hi=pm.h;let w=u32(wi);let h=u32(hi);let r=clamp(pm.s,1,${R});` +
    `let bx=i32(wid.x)*${wgSize};let by=i32(wid.y)*${wgSize};var lf=0u;` +
    `for(var i=lid;i<${aw * aw}u;i+=${th}u){` +
    `let a=ra(clamp(bx+i32(${lx})-${pad},0,wi-1),clamp(by+i32(${ly})-${pad},0,hi-1));wb12[i]=a;lf|=select(2u,1u,a>=128u);}` +
    `if(lf!=0u){atomicOr(&tf12,lf);}workgroupBarrier();` +
    `if(lid==0u){tu12=atomicLoad(&tf12);}let fl=workgroupUniformLoad(&tu12);` +
    `if(fl!=3u){if(id.x<w&&id.y<h){textureStore(oa,vec2i(id.xy),vec4f(select(0.0,1.0,fl==1u),0.0,0.0,1.0));}return;}` +
    `for(var i=lid;i<${sw * sw}u;i+=${th}u){` +
    `let sy=${syS};let sx=i32(i)-sy*${sw};let gx=bx+sx-${R};let gy=by+sy-${R};` +
    `if(u32(gx)>=w||u32(gy)>=h){ws12[i]=U0;continue;}` +
    `let ai=(sy+1)*${aw}+sx+1;let u=wb12[ai];if(u==0u){ws12[i]=U0;continue;}` +
    `let n0=wb12[ai-${aw + 1}];let n1=wb12[ai-${aw}];let n2=wb12[ai-${aw - 1}];let n3=wb12[ai-1];let n5=wb12[ai+1];let n6=wb12[ai+${aw - 1}];let n7=wb12[ai+${aw}];let n8=wb12[ai+${aw + 1}];` +
    `if(u>=128u){if(((n0&n1&n2&n3&n5&n6&n7&n8)&128u)!=0u){ws12[i]=U1;continue;}}` +
    `else if(((n0|n1|n2|n3|n5|n6|n7|n8)&128u)==0u){ws12[i]=U0;continue;}` +
    `let sd=mkSeed(u,n0,n1,n2,n3,n5,n6,n7,n8);ws12[i]=sd;if((sd|1u)!=U1){atomicOr(&rs12[u32(sy)],1u<<u32(sx));}}` +
    `workgroupBarrier();let ur=u32(r);` +
    `for(var i=lid;i<${hc}u;i+=${th}u){` +
    `let tx=i32(${txE});let sy=i32(${syE});let rm0=atomicLoad(&rs12[u32(sy)]);` +
    `if(rm0==0u){wb12[i]=U0;continue;}` +
    `let rb=sy*${sw};let cx=tx+${R};var bd=0x7fffffff;var best=U0;` +
    `if((rm0&(1u<<u32(cx)))!=0u){let s=up(ws12[u32(rb+cx)]);bd=s.x*s.x+s.y*s.y;best=pk(s.x,s.y,false);}` +
    `var lm=extractBits(rm0,u32(cx-r),ur);` +
    `for(var t=0;t<2&&lm!=0u;t++){let b=firstLeadingBit(lm);let k=r-i32(b);let lb=k*128-80;if(lb*lb>=bd){break;}` +
    `let s=up(ws12[u32(rb+cx-k)]);let vx=s.x-k*128;let d2=vx*vx+s.y*s.y;if(d2<bd){bd=d2;best=pk(vx,s.y,false);}lm^=1u<<b;}` +
    `var rm=extractBits(rm0,u32(cx+1),ur);` +
    `for(var t=0;t<2&&rm!=0u;t++){let dx=i32(firstTrailingBit(rm))+1;let lb=dx*128-80;if(lb*lb>=bd){break;}` +
    `let s=up(ws12[u32(rb+cx+dx)]);let vx=s.x+dx*128;let d2=vx*vx+s.y*s.y;if(d2<bd){bd=d2;best=pk(vx,s.y,false);}rm&=rm-1u;}` +
    `wb12[i]=best;if((best|1u)!=U1){atomicOr(&cm12[u32(tx)],1u<<u32(sy));}}` +
    `workgroupBarrier();` +
    `if(id.x<w&&id.y<h){let tx=lid3.x;let cy=i32(lid3.y)+${R};let ins=(ws12[u32(cy*${sw}+i32(tx)+${R})]&1u)!=0u;` +
    `let cm=atomicLoad(&cm12[tx]);if(cm==0u){textureStore(oa,vec2i(id.xy),vec4f(select(0.0,1.0,ins),0.0,0.0,1.0));return;}` +
    `let c=wb12[(u32(cy)<<${ts})+tx];var bd=0xffffffffu;if((c|1u)!=U1){let v=up(c);bd=u32(v.x*v.x+v.y*v.y);}` +
    `var um=extractBits(cm,u32(cy-r),ur);` +
    `while(um!=0u){let b=firstLeadingBit(um);let k=r-i32(b);let lb=k*128-80;if(u32(lb*lb)>=bd){break;}` +
    `let v=up(wb12[(u32(cy-k)<<${ts})+tx]);let vy=v.y-k*128;let d2=u32(v.x*v.x+vy*vy);if(d2<bd){bd=d2;}um^=1u<<b;}` +
    `var dm=extractBits(cm,u32(cy+1),ur);` +
    `while(dm!=0u){let dy=i32(firstTrailingBit(dm))+1;let lb=dy*128-80;if(u32(lb*lb)>=bd){break;}` +
    `let v=up(wb12[(u32(cy+dy)<<${ts})+tx]);let vy=v.y+dy*128;let d2=u32(v.x*v.x+vy*vy);if(d2<bd){bd=d2;}dm&=dm-1u;}` +
    `textureStore(oa,vec2i(id.xy),vec4f(ed(bd,ins),0.0,0.0,1.0));}}\n`
  )
}

function buildTiledWideWgsl(wgSize: 8 | 16): string {
  const R = 17
  const wg = `${wgSize},${wgSize}`
  const th = wgSize * wgSize
  const maxSw = wgSize + 2 * R
  const maxAw = wgSize + 2 * (R + 1)
  const bufSize = Math.max(((maxAw + 3) >> 2) * maxAw, wgSize * maxSw)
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
    `let rb=sy*sw;let cx=tx+r;let c=ws32[u32(rb+cx)];var bd=0x7fffffff;var best=U0;` +
    `if((c|1u)!=U1){let s=up(c);bd=s.x*s.x+s.y*s.y;best=pk(s.x,s.y,false);}` +
    `for(var k=1;k<=r;k++){let lb=k*128-80;if(lb*lb>=bd){break;}` +
    `let rL=ws32[u32(rb+cx-k)];if((rL|1u)!=U1){let s=up(rL);let vx=s.x-k*128;let d2=vx*vx+s.y*s.y;if(d2<bd){bd=d2;best=pk(vx,s.y,false);}}` +
    `let rR=ws32[u32(rb+cx+k)];if((rR|1u)!=U1){let s=up(rR);let vx=s.x+k*128;let d2=vx*vx+s.y*s.y;if(d2<bd){bd=d2;best=pk(vx,s.y,false);}}}` +
    `wb32[i]=best;}workgroupBarrier();` +
    `if(id.x<w&&id.y<h){` +
    `let tx=i32(lid3.x);let ty=i32(lid3.y);let ins=(ws32[u32((ty+r)*sw+tx+r)]&1u)!=0u;var bd=0xffffffffu;` +
    `let c=wb32[u32((ty+r)*${wgSize}+tx)];if((c|1u)!=U1){let v=up(c);bd=u32(v.x*v.x+v.y*v.y);}` +
    `for(var k=1;k<=r;k++){let lb=k*128-80;if(u32(lb*lb)>=bd){break;}` +
    `let rU=wb32[u32((ty+r-k)*${wgSize}+tx)];if((rU|1u)!=U1){let v=up(rU);let vy=v.y-k*128;let d2=u32(v.x*v.x+vy*vy);if(d2<bd){bd=d2;}}` +
    `let rD=wb32[u32((ty+r+k)*${wgSize}+tx)];if((rD|1u)!=U1){let v=up(rD);let vy=v.y+k*128;let d2=u32(v.x*v.x+vy*vy);if(d2<bd){bd=d2;}}}` +
    `textureStore(oa,vec2i(id.xy),vec4f(ed(bd,ins),0.0,0.0,1.0));}}\n`
  )
}

export function buildJfaWgsl(
  workgroupSize: 8 | 16,
  directStore: boolean,
  includeTiled = true,
  includeWideTiled = includeTiled,
): string {
  const wg = `${workgroupSize},${workgroupSize}`
  return (
    `struct P{w:i32,h:i32,s:i32,r:f32}\n` +
    `@group(0) @binding(0) var<uniform> pm:P;\n` +
    `@group(0) @binding(1) var rt:texture_2d<f32>;\n` +
    `@group(0) @binding(1) var<storage,read> si:array<u32>;\n` +
    `@group(0) @binding(2) var<storage,read_write> so:array<u32>;\n` +
    (directStore ? '@group(0) @binding(2) var oa:texture_storage_2d<r8unorm, write>;\n' : '') +
    `const U0:u32=0x7ffffffeu;const U1:u32=0x7fffffffu;const SQ2:f32=1.41421356;\n` +
    `fn ra(x:i32,y:i32)->u32{return u32(fma(textureLoad(rt,vec2i(x,y),0).a,255.0,0.5));}\n` +
    `fn pk(qx:i32,qy:i32,ins:bool)->u32{return(u32(qy)<<16u)|((u32(qx)&0x7fffu)<<1u)|select(0u,1u,ins);}\n` +
    // The x of a seed is sign-extended with mask, xor and subtract, never with `(s<<16u)>>17u`:
    // Mali-G715 (Pixel 8, Chrome 152) compiles that shift pair to 0, which made every bake wrong.
    `fn up(v:u32)->vec2i{let s=bitcast<i32>(v);return vec2i((((s>>1u)&0x7fff)^0x4000)-0x4000,s>>16u);}\n` +
    `fn ed(d:u32,ins:bool)->f32{return select(clamp(fma(sqrt(f32(d)),pm.r*select(-0.0078125,0.0078125,ins),0.5),0.0,1.0),select(0.0,1.0,ins),d==0xffffffffu);}\n` +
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
    `if(ins&&!aa){return pk(0,0,true);}return select(U0,U1,ins);}\n` +
    `var<workgroup> rs:array<u32,196>;var<workgroup> rtf:atomic<u32>;var<workgroup> rtu:u32;\n` +
    `@compute @workgroup_size(64,1) fn sepHorizMain(@builtin(workgroup_id) wid:vec3u,@builtin(local_invocation_index) lid:u32){\n` +
    `let wi=pm.w;let hi=pm.h;let w=u32(wi);let h=u32(hi);let y=i32(wid.y);if(u32(y)>=h){return;}` +
    `let r=clamp(pm.s,1,65);let bx=i32(wid.x)*64;let sw=u32(64+2*r);let ym=max(0,y-1);let yp=min(hi-1,y+1);var lf=0u;` +
    `for(var i=lid;i<sw;i+=64u){let gx=bx+i32(i)-r;if(u32(gx)>=w){rs[i]=U0;continue;}` +
    `let u=ra(gx,y);if(u==0u){rs[i]=U0;continue;}let xm=max(0,gx-1);let xp=min(wi-1,gx+1);` +
    `let sd=mkSeed(u,ra(xm,ym),ra(gx,ym),ra(xp,ym),ra(xm,y),ra(xp,y),ra(xm,yp),ra(gx,yp),ra(xp,yp));` +
    `rs[i]=sd;if((sd|1u)!=U1){lf=1u;}}` +
    `if(lf!=0u){atomicOr(&rtf,lf);}workgroupBarrier();if(lid==0u){rtu=atomicLoad(&rtf);}let fl=workgroupUniformLoad(&rtu);` +
    `let gx=bx+i32(lid);if(u32(gx)>=w){return;}let ix=u32(y)*w+u32(gx);let cx=i32(lid)+r;let ins=(rs[u32(cx)]&1u)!=0u;` +
    `if(fl==0u){so[ix]=select(U0,U1,ins);return;}` +
    `let c=rs[u32(cx)];var bd=0x7fffffff;var best=select(U0,U1,ins);` +
    `if((c|1u)!=U1){let s=up(c);bd=s.x*s.x+s.y*s.y;best=pk(s.x,s.y,ins);}` +
    `for(var k=1;k<=r;k++){let lb=k*128-80;if(lb*lb>=bd){break;}` +
    `let rL=rs[u32(cx-k)];if((rL|1u)!=U1){let s=up(rL);let vx=s.x-k*128;let d2=vx*vx+s.y*s.y;if(d2<bd){bd=d2;best=pk(vx,s.y,ins);}}` +
    `let rR=rs[u32(cx+k)];if((rR|1u)!=U1){let s=up(rR);let vx=s.x+k*128;let d2=vx*vx+s.y*s.y;if(d2<bd){bd=d2;best=pk(vx,s.y,ins);}}}` +
    `so[ix]=best;}\n` +
    `fn sv(x:i32,y:i32,wi:i32,hi:i32,r:i32)->f32{let ix=u32(y*wi+x);let ins=(si[ix]&1u)!=0u;var bd=0xffffffffu;` +
    `let c=si[ix];if((c|1u)!=U1){let v=up(c);bd=u32(v.x*v.x+v.y*v.y);}` +
    `for(var k=1;k<=r;k++){let lb=k*128-80;if(u32(lb*lb)>=bd){break;}` +
    `if(y>=k){let rU=si[u32((y-k)*wi+x)];if((rU|1u)!=U1){let v=up(rU);let vy=v.y-k*128;let d2=u32(v.x*v.x+vy*vy);if(d2<bd){bd=d2;}}}` +
    `if(y+k<hi){let rD=si[u32((y+k)*wi+x)];if((rD|1u)!=U1){let v=up(rD);let vy=v.y+k*128;let d2=u32(v.x*v.x+vy*vy);if(d2<bd){bd=d2;}}}` +
    `}return ed(bd,ins);}\n` +
    (directStore
      ? (workgroupSize === 16
          ? `var<workgroup> vs:array<u32,800>;var<workgroup> vf0:array<atomic<u32>,16>;var<workgroup> vf1:array<atomic<u32>,16>;\n` +
            `fn bm(m0:u32,m1:u32,lo:i32,r:i32)->u32{let ur=u32(r);` +
            `if(lo>=32){return extractBits(m1,u32(lo-32),ur);}` +
            `if(lo+r<=32){return extractBits(m0,u32(lo),ur);}` +
            `return(m0>>u32(lo))|(extractBits(m1,0u,u32(lo+r-32))<<u32(32-lo));}\n` +
            `@compute @workgroup_size(16,16) fn sepVertStoreMain(@builtin(global_invocation_id) id:vec3u,@builtin(workgroup_id) wid:vec3u,@builtin(local_invocation_id) lid3:vec3u,@builtin(local_invocation_index) lid:u32){\n` +
            `let wi=pm.w;let hi=pm.h;let w=u32(wi);let h=u32(hi);` +
            `if(pm.s<=17){let r=max(pm.s,1);let rows=16+2*r;let tot=u32(rows<<4);let bx=i32(wid.x)*16;let by=i32(wid.y)*16;` +
            `for(var i=lid;i<tot;i+=256u){let tx=i32(i&15u);let sy=i32(i>>4u);let gx=bx+tx;let gy=by+sy-r;` +
            `if(u32(gx)<w&&u32(gy)<h){let v=si[u32(gy)*w+u32(gx)];vs[i]=v;if((v|1u)!=U1){` +
            `if(sy<32){atomicOr(&vf0[u32(tx)],1u<<u32(sy));}else{atomicOr(&vf1[u32(tx)],1u<<u32(sy-32));}}}else{vs[i]=U0;}}` +
            `workgroupBarrier();if(id.x>=w||id.y>=h){return;}` +
            `let tx=lid3.x;let cy=i32(lid3.y)+r;let c=vs[(u32(cy)<<4u)+tx];let ins=(c&1u)!=0u;` +
            `let m0=atomicLoad(&vf0[tx]);let m1=select(0u,atomicLoad(&vf1[tx]),rows>32);` +
            `if((m0|m1)==0u){textureStore(oa,vec2i(id.xy),vec4f(select(0.0,1.0,ins),0.0,0.0,1.0));return;}` +
            `var bd=0xffffffffu;if((c|1u)!=U1){let v=up(c);bd=u32(v.x*v.x+v.y*v.y);}` +
            `var um=extractBits(m0,lid3.y,u32(r));` +
            `while(um!=0u){let b=firstLeadingBit(um);let k=r-i32(b);let lb=k*128-80;if(u32(lb*lb)>=bd){break;}` +
            `let v=up(vs[(u32(cy-k)<<4u)+tx]);let vy=v.y-k*128;let d2=u32(v.x*v.x+vy*vy);if(d2<bd){bd=d2;}um^=1u<<b;}` +
            `var dm=bm(m0,m1,cy+1,r);` +
            `while(dm!=0u){let dy=i32(firstTrailingBit(dm))+1;let lb=dy*128-80;if(u32(lb*lb)>=bd){break;}` +
            `let v=up(vs[(u32(cy+dy)<<4u)+tx]);let vy=v.y+dy*128;let d2=u32(v.x*v.x+vy*vy);if(d2<bd){bd=d2;}dm&=dm-1u;}` +
            `textureStore(oa,vec2i(id.xy),vec4f(ed(bd,ins),0.0,0.0,1.0));return;}` +
            `if(id.x>=w||id.y>=h){return;}` +
            `textureStore(oa,vec2i(id.xy),vec4f(sv(i32(id.x),i32(id.y),wi,hi,pm.s),0.0,0.0,1.0));}\n`
          : `@compute @workgroup_size(${wg}) fn sepVertStoreMain(@builtin(global_invocation_id) id:vec3u){\n` +
            `let wi=pm.w;let hi=pm.h;if(id.x>=u32(wi)||id.y>=u32(hi)){return;}` +
            `textureStore(oa,vec2i(id.xy),vec4f(sv(i32(id.x),i32(id.y),wi,hi,pm.s),0.0,0.0,1.0));}\n`) +
        (includeTiled
          ? buildTiled12Wgsl(workgroupSize) +
            (includeWideTiled ? buildTiledWideWgsl(workgroupSize) : '') +
            (workgroupSize === 16
              ? `var<workgroup> ha12:array<u32,480>;var<workgroup> hs12:array<u32,312>;var<workgroup> hf12:array<atomic<u32>,4>;\n` +
                `@compute @workgroup_size(64,4) fn sepHorizPx12(@builtin(workgroup_id) wid:vec3u,@builtin(local_invocation_id) lid3:vec3u,@builtin(local_invocation_index) lid:u32){\n` +
                `let wi=pm.w;let hi=pm.h;let w=u32(wi);let h=u32(hi);let r=clamp(pm.s,1,7);let bx=i32(wid.x)*64;let by=i32(wid.y)*4;` +
                `for(var i=lid;i<480u;i+=256u){let ly=i32(i)/80;ha12[i]=ra(clamp(bx+i32(i)-ly*80-8,0,wi-1),clamp(by+ly-1,0,hi-1));}` +
                `workgroupBarrier();` +
                `for(var i=lid;i<312u;i+=256u){let sy=i32(i)/78;let sx=i32(i)-sy*78;let gx=bx+sx-7;let gy=by+sy;` +
                `if(u32(gx)>=w||u32(gy)>=h){hs12[i]=U0;continue;}` +
                `let ai=(sy+1)*80+sx+1;let u=ha12[ai];if(u==0u){hs12[i]=U0;continue;}` +
                `let n0=ha12[ai-81];let n1=ha12[ai-80];let n2=ha12[ai-79];let n3=ha12[ai-1];let n5=ha12[ai+1];let n6=ha12[ai+79];let n7=ha12[ai+80];let n8=ha12[ai+81];` +
                `if(u>=128u){if(((n0&n1&n2&n3&n5&n6&n7&n8)&128u)!=0u){hs12[i]=U1;continue;}}` +
                `else if(((n0|n1|n2|n3|n5|n6|n7|n8)&128u)==0u){hs12[i]=U0;continue;}` +
                `let sd=mkSeed(u,n0,n1,n2,n3,n5,n6,n7,n8);hs12[i]=sd;if((sd|1u)!=U1){atomicOr(&hf12[u32(sy)],1u);}}` +
                `workgroupBarrier();` +
                `let lx=i32(lid3.x);let ly=i32(lid3.y);let gx=bx+lx;let gy=by+ly;if(u32(gx)>=w||u32(gy)>=h){return;}` +
                `let ix=u32(gy)*w+u32(gx);let cx=lx+7;let rb=ly*78;let ins=(hs12[u32(rb+cx)]&1u)!=0u;` +
                `if(atomicLoad(&hf12[u32(ly)])==0u){so[ix]=select(U0,U1,ins);return;}` +
                `let c=hs12[u32(rb+cx)];var bd=0x7fffffff;var best=select(U0,U1,ins);` +
                `if((c|1u)!=U1){let s=up(c);bd=s.x*s.x+s.y*s.y;best=pk(s.x,s.y,ins);}` +
                `for(var k=1;k<=r;k++){let lb=k*128-80;if(lb*lb>=bd){break;}` +
                `let rL=hs12[u32(rb+cx-k)];if((rL|1u)!=U1){let s=up(rL);let vx=s.x-k*128;let d2=vx*vx+s.y*s.y;if(d2<bd){bd=d2;best=pk(vx,s.y,ins);}}` +
                `let rR=hs12[u32(rb+cx+k)];if((rR|1u)!=U1){let s=up(rR);let vx=s.x+k*128;let d2=vx*vx+s.y*s.y;if(d2<bd){bd=d2;best=pk(vx,s.y,ins);}}}` +
                `so[ix]=best;}\n` +
                `var<workgroup> vs12:array<u32,480>;var<workgroup> vf12:array<atomic<u32>,16>;\n` +
                `@compute @workgroup_size(16,16) fn sepVertPx12(@builtin(global_invocation_id) id:vec3u,@builtin(workgroup_id) wid:vec3u,@builtin(local_invocation_id) lid3:vec3u,@builtin(local_invocation_index) lid:u32){\n` +
                `let wi=pm.w;let hi=pm.h;let w=u32(wi);let h=u32(hi);let r=clamp(pm.s,1,7);let bx=i32(wid.x)*16;let by=i32(wid.y)*16;` +
                `for(var i=lid;i<480u;i+=256u){let tx=i32(i&15u);let sy=i32(i>>4u);let gx=bx+tx;let gy=by+sy-7;` +
                `if(u32(gx)<w&&u32(gy)<h){let v=si[u32(gy)*w+u32(gx)];vs12[i]=v;if((v|1u)!=U1){atomicOr(&vf12[u32(tx)],1u<<u32(sy));}}else{vs12[i]=U0;}}` +
                `workgroupBarrier();if(id.x>=w||id.y>=h){return;}` +
                `let tx=lid3.x;let cy=i32(lid3.y)+7;let c=vs12[(u32(cy)<<4u)+tx];let ins=(c&1u)!=0u;` +
                `let cm=atomicLoad(&vf12[tx]);if(cm==0u){textureStore(oa,vec2i(id.xy),vec4f(select(0.0,1.0,ins),0.0,0.0,1.0));return;}` +
                `var bd=0xffffffffu;if((c|1u)!=U1){let v=up(c);bd=u32(v.x*v.x+v.y*v.y);}let ur=u32(r);` +
                `var um=extractBits(cm,u32(cy-r),ur);` +
                `while(um!=0u){let b=firstLeadingBit(um);let k=r-i32(b);let lb=k*128-80;if(u32(lb*lb)>=bd){break;}` +
                `let v=up(vs12[(u32(cy-k)<<4u)+tx]);let vy=v.y-k*128;let d2=u32(v.x*v.x+vy*vy);if(d2<bd){bd=d2;}um^=1u<<b;}` +
                `var dm=extractBits(cm,u32(cy+1),ur);` +
                `while(dm!=0u){let dy=i32(firstTrailingBit(dm))+1;let lb=dy*128-80;if(u32(lb*lb)>=bd){break;}` +
                `let v=up(vs12[(u32(cy+dy)<<4u)+tx]);let vy=v.y+dy*128;let d2=u32(v.x*v.x+vy*vy);if(d2<bd){bd=d2;}dm&=dm-1u;}` +
                `textureStore(oa,vec2i(id.xy),vec4f(ed(bd,ins),0.0,0.0,1.0));}\n`
              : '')
          : '')
      : `@vertex fn fullscreenVert(@builtin(vertex_index) vid:u32)->@builtin(position) vec4f{` +
        `let x=f32((vid<<1u)&2u);let y=f32(vid&2u);return vec4f(x*2.0-1.0,1.0-y*2.0,0.0,1.0);}\n` +
        `@fragment fn resolveFrag(@builtin(position) pos:vec4f)->@location(0) vec4f{` +
        `let px=vec2i(pos.xy);return vec4f(sv(px.x,px.y,pm.w,pm.h,pm.s),0.0,0.0,1.0);}`)
  )
}

/** @internal Default compatibility-mode (`8×8`, Core WebGPU 1.0) WGSL atlas shader. */
export const JFA_WGSL = /* @__PURE__ */ buildJfaWgsl(8, false)

/** @internal The mip blit (`mipVert`, `mipFrag`) the Three-free entry appends to `JFA_WGSL`. */
export const MIP_WGSL = /* wgsl */ `
@group(0) @binding(0) var mipSrc: texture_2d<f32>;
@group(0) @binding(1) var mipSampler: sampler;

struct MipVarying {
  @builtin(position) pos: vec4f,
  @location(0) uv: vec2f,
}

@vertex
fn mipVert(@builtin(vertex_index) vid: u32) -> MipVarying {
  let x = f32((vid << 1u) & 2u);
  let y = f32(vid & 2u);
  var out: MipVarying;
  out.pos = vec4f(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
  out.uv = vec2f(x, y);
  return out;
}

@fragment
fn mipFrag(in: MipVarying) -> @location(0) vec4f {
  return textureSampleLevel(mipSrc, mipSampler, in.uv, 0.0);
}
`

/**
 * @internal Single-pass 16×16 shared-memory SPD compute mipmap kernel for `r8unorm` SDF atlases
 * (up to 4 consecutive even 2×2 reductions per dispatch + polyphase 3-tap box odd fallback).
 */
export const MIP_SPD_WGSL = /* wgsl */ `
struct MipSpd {
  srcW: u32,
  srcH: u32,
  count: u32,
  pad: u32,
}
@group(0) @binding(0) var<uniform> S: MipSpd;
@group(0) @binding(1) var srcTex: texture_2d<f32>;
@group(0) @binding(2) var dst0: texture_storage_2d<r8unorm, write>;
@group(0) @binding(3) var dst1: texture_storage_2d<r8unorm, write>;
@group(0) @binding(4) var dst2: texture_storage_2d<r8unorm, write>;
@group(0) @binding(5) var dst3: texture_storage_2d<r8unorm, write>;

var<workgroup> wg_px: array<f32, 256>;
var<workgroup> wg_px2: array<f32, 64>;

fn taps(i: u32, n: u32) -> vec3f {
  if (n == 1u) { return vec3f(1.0, 0.0, 0.0); }
  if ((n & 1u) == 0u) { return vec3f(0.5, 0.5, 0.0); }
  let h = f32(n >> 1u);
  return vec3f(h - f32(i), h, f32(i) + 1.0) / f32(n);
}

@compute @workgroup_size(16, 16)
fn mipSpdMain(
  @builtin(workgroup_id) wid: vec3u,
  @builtin(local_invocation_id) lid: vec3u,
  @builtin(local_invocation_index) lidx: u32,
) {
  let x1 = wid.x * 16u + lid.x;
  let y1 = wid.y * 16u + lid.y;
  if (S.count == 0u) {
    let dst = max(vec2u(1u), vec2u(S.srcW >> 1u, S.srcH >> 1u));
    if (x1 < dst.x && y1 < dst.y) {
      let wx = taps(x1, S.srcW);
      let wy = taps(y1, S.srcH);
      var acc = 0.0;
      for (var ty = 0u; ty < 3u; ty++) {
        let fy = wy[ty];
        if (fy == 0.0) { continue; }
        let sy = i32(min(2u * y1 + ty, S.srcH - 1u));
        for (var tx = 0u; tx < 3u; tx++) {
          let fx = wx[tx];
          if (fx == 0.0) { continue; }
          let sx = i32(min(2u * x1 + tx, S.srcW - 1u));
          acc += fx * fy * textureLoad(srcTex, vec2i(sx, sy), 0).r;
        }
      }
      textureStore(dst0, vec2i(i32(x1), i32(y1)), vec4f(acc, 0.0, 0.0, 1.0));
    }
    return;
  }
  if (x1 < (S.srcW >> 1u) && y1 < (S.srcH >> 1u)) {
    let sx = i32(2u * x1);
    let sy = i32(2u * y1);
    let p = 0.25 * (
      textureLoad(srcTex, vec2i(sx, sy), 0).r +
      textureLoad(srcTex, vec2i(sx + 1, sy), 0).r +
      textureLoad(srcTex, vec2i(sx, sy + 1), 0).r +
      textureLoad(srcTex, vec2i(sx + 1, sy + 1), 0).r
    );
    textureStore(dst0, vec2i(i32(x1), i32(y1)), vec4f(p, 0.0, 0.0, 1.0));
    if (S.count >= 2u) { wg_px[lidx] = p; }
  }
  for (var s = 1u; s < S.count; s++) {
    workgroupBarrier();
    let dim = 16u >> s;
    if (lid.x < dim && lid.y < dim) {
      let gx = wid.x * dim + lid.x;
      let gy = wid.y * dim + lid.y;
      if (gx < (S.srcW >> (s + 1u)) && gy < (S.srcH >> (s + 1u))) {
        let stride = dim << 1u;
        let i = (2u * lid.y) * stride + 2u * lid.x;
        var p: f32;
        if ((s & 1u) == 1u) {
          p = 0.25 * (wg_px[i] + wg_px[i + 1u] + wg_px[i + stride] + wg_px[i + stride + 1u]);
        } else {
          p = 0.25 * (wg_px2[i] + wg_px2[i + 1u] + wg_px2[i + stride] + wg_px2[i + stride + 1u]);
        }
        let pos = vec2i(i32(gx), i32(gy));
        if (s == 1u) {
          textureStore(dst1, pos, vec4f(p, 0.0, 0.0, 1.0));
        } else if (s == 2u) {
          textureStore(dst2, pos, vec4f(p, 0.0, 0.0, 1.0));
        } else {
          textureStore(dst3, pos, vec4f(p, 0.0, 0.0, 1.0));
        }
        if (s + 1u < S.count) {
          let o = lid.y * dim + lid.x;
          if ((s & 1u) == 1u) { wg_px2[o] = p; } else { wg_px[o] = p; }
        }
      }
    }
  }
}
`

/**
 * @internal GPU colour-band classifier + separable nearest-ink bleed shader writing directly
 * into an sRGB render attachment (`rgba8unorm-srgb`) for hardware linearisation and mipmapping.
 */
export const COLOR_BLEED_WGSL = /* wgsl */ `
struct BleedParams {
  w: u32,
  h: u32,
  r: u32,
  pad: u32,
}
@group(0) @binding(0) var<uniform> B: BleedParams;
@group(0) @binding(1) var whiteTex: texture_2d<f32>;
@group(0) @binding(2) var blackTex: texture_2d<f32>;
@group(0) @binding(3) var<storage, read_write> rawOut: array<u32>;
@group(0) @binding(4) var<storage, read_write> hSeedOut: array<u32>;
@group(0) @binding(5) var<storage, read> rawIn: array<u32>;
@group(0) @binding(6) var<storage, read> hSeedIn: array<u32>;

@compute @workgroup_size(64, 1)
fn classifyMain(@builtin(global_invocation_id) gid: vec3u) {
  let x = gid.x;
  let y = gid.y;
  if (x >= B.w || y >= B.h) { return; }
  let wv = vec4u(floor(textureLoad(whiteTex, vec2i(i32(x), i32(y)), 0) * 255.0 + 0.5));
  let bv = vec4u(floor(textureLoad(blackTex, vec2i(i32(x), i32(y)), 0) * 255.0 + 0.5));
  var res = 0u;
  if (wv.a >= 128u) {
    if (wv.r >= bv.r + 128u && wv.g >= bv.g + 128u && wv.b >= bv.b + 128u) {
      res = 2u;
    } else {
      res = bv.r | (bv.g << 8u) | (bv.b << 16u) | (255u << 24u);
    }
  }
  rawOut[y * B.w + x] = res;
}

@compute @workgroup_size(64, 1)
fn horizMain(@builtin(global_invocation_id) gid: vec3u) {
  let x = gid.x;
  let y = gid.y;
  if (x >= B.w || y >= B.h) { return; }
  let row = y * B.w;
  let r0 = rawOut[row + x];
  if (r0 != 0u) {
    hSeedOut[row + x] = x | (select(2u, 1u, (r0 >> 24u) != 0u) << 30u);
    return;
  }
  let xLo = select(0u, x - B.r, x > B.r);
  let xHi = min(B.w - 1u, x + B.r);
  var bestD = 0x7fffffffu;
  var bestV = 0u;
  for (var sx = xLo; sx <= xHi; sx++) {
    let rv = rawOut[row + sx];
    if (rv != 0u) {
      let d = u32(abs(i32(sx) - i32(x)));
      if (d < bestD) {
        bestD = d;
        bestV = sx | (select(2u, 1u, (rv >> 24u) != 0u) << 30u);
      }
    }
  }
  hSeedOut[row + x] = bestV;
}

@vertex
fn bleedVert(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4f {
  let x = f32((vid << 1u) & 2u);
  let y = f32(vid & 2u);
  return vec4f(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
}

@fragment
fn bleedResolveFrag(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let x = u32(pos.x);
  let y = u32(pos.y);
  let idx = y * B.w + x;
  let r0 = rawIn[idx];
  var rgba = 0u;
  if (r0 != 0u) {
    rgba = select(0u, r0, (r0 >> 24u) != 0u);
  } else {
    let yLo = select(0u, y - B.r, y > B.r);
    let yHi = min(B.h - 1u, y + B.r);
    var bestD2 = 0x7fffffffu;
    for (var sy = yLo; sy <= yHi; sy++) {
      let hs = hSeedIn[sy * B.w + x];
      if (hs != 0u) {
        let sx = hs & 0x3fffffffu;
        let kind = hs >> 30u;
        let dx = i32(sx) - i32(x);
        let dy = i32(sy) - i32(y);
        let d2 = u32(dx * dx + dy * dy);
        if (d2 < bestD2) {
          bestD2 = d2;
          rgba = select(0u, rawIn[sy * B.w + sx], kind == 1u);
        }
      }
    }
  }
  if ((rgba >> 24u) == 0u) { return vec4f(0.0); }
  let c = vec3f(f32(rgba & 255u), f32((rgba >> 8u) & 255u), f32((rgba >> 16u) & 255u)) * (1.0 / 255.0);
  let lin = select(c * (1.0 / 12.92), pow((c + 0.055) * (1.0 / 1.055), vec3f(2.4)), c > vec3f(0.04045));
  return vec4f(lin, 1.0);
}
`
