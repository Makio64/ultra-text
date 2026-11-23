const NEIGHBORS = [
  [-1, -1],
  [0, -1],
  [1, -1],
  [-1, 0],
  [1, 0],
  [-1, 1],
  [0, 1],
  [1, 1],
] as const

function buildSeedBody(): string {
  return NEIGHBORS.map(([dx, dy], i) => {
    const upd =
      dx && dy
        ? `sum+=vec2f(${dx < 0 ? '-c' : 'c'},${dy < 0 ? '-c' : 'c'});`
        : `${dx ? 'sum.x' : 'sum.y'}${(dx || dy) < 0 ? '-=' : '+='}c;`
    return `if(w${i}<0x80000000u){let c=excess/f32(here-(w${i}>>24u));${upd}count+=1.0;}`
  }).join('')
}

function buildJumpBody(stepVar: string, offsetExpr: string, updatePos: boolean): string {
  const row0 = stepVar === '1' ? 'index-wi' : `(y-${stepVar})*wi+x`
  const row2 = stepVar === '1' ? 'index+wi' : `(y+${stepVar})*wi+x`
  const taps = NEIGHBORS.map(([dx, dy], i) => {
    const cx = dx ? `((rs<<16u)>>17u)${dx < 0 ? '-' : '+'}${offsetExpr}` : '(rs<<16u)>>17u'
    const cy = dy ? `(rs>>16u)${dy < 0 ? '-' : '+'}${offsetExpr}` : 'rs>>16u'
    return `if((n${i}|1u)!=UNSEEDED_IN){let rs=bitcast<i32>(n${i});let cx=${cx};let cy=${cy};let d=u32(cx*cx+cy*cy);if(d<bestDist){bestDist=d;${updatePos ? 'bestX=cx;bestY=cy;' : ''}}}`
  }).join('')
  const ny = stepVar === '1' ? 'y+dy' : `y+${stepVar}*dy`
  const nx = stepVar === '1' ? 'x+dx' : `x+${stepVar}*dx`
  return (
    `if(x>=${stepVar}&&x+${stepVar}<wi&&y>=${stepVar}&&y+${stepVar}<hi){` +
    `let r0=${row0};let r2=${row2};` +
    `let n0=inputSeeds[r0-${stepVar}];let n1=inputSeeds[r0];let n2=inputSeeds[r0+${stepVar}];` +
    `let n3=inputSeeds[index-${stepVar}];let n4=inputSeeds[index+${stepVar}];` +
    `let n5=inputSeeds[r2-${stepVar}];let n6=inputSeeds[r2];let n7=inputSeeds[r2+${stepVar}];` +
    `let andN=n0&n1&n2&n3&n4&n5&n6&n7;let orN=n0|n1|n2|n3|n4|n5|n6|n7;` +
    `if((((andN^UNSEEDED_IN)|(orN^UNSEEDED_IN))&0xfffffffeu)!=0u){${taps}}` +
    `}else{` +
    `for(var dy=-1;dy<=1;dy++){let ny=${ny};if(u32(ny)<h){let row=ny*wi;let offY=dy*${offsetExpr};` +
    `for(var dx=-1;dx<=1;dx++){let nx=${nx};if((dx!=0||dy!=0)&&u32(nx)<w){let raw=inputSeeds[row+nx];` +
    `if((raw|1u)!=UNSEEDED_IN){let rs=bitcast<i32>(raw);let cx=((rs<<16u)>>17u)+dx*${offsetExpr};let cy=(rs>>16u)+offY;let dist=u32(cx*cx+cy*cy);` +
    `if(dist<bestDist){bestDist=dist;${updatePos ? 'bestX=cx;bestY=cy;' : ''}}}}}}}` +
    `}`
  )
}

function buildTiledSeed(aw: number): string {
  return NEIGHBORS.map(([dx, dy], i) => {
    const upd =
      dx && dy
        ? `sum+=vec2f(${dx < 0 ? '-c' : 'c'},${dy < 0 ? '-c' : 'c'});`
        : `${dx ? 'sum.x' : 'sum.y'}${(dx || dy) < 0 ? '-=' : '+='}c;`
    return `if(w${i}<128u){let c=excess/f32(here-w${i});${upd}count+=1.0;}`
  })
    .join('')
    .replace(
      /^/,
      `let w0=wgA[aIdx-${aw + 1}];let w1=wgA[aIdx-${aw}];let w2=wgA[aIdx-${aw - 1}];` +
        `let w3=wgA[aIdx-1];let w4=wgA[aIdx+1];` +
        `let w5=wgA[aIdx+${aw - 1}];let w6=wgA[aIdx+${aw}];let w7=wgA[aIdx+${aw + 1}];` +
        `if((w0&w1&w2&w3&w4&w5&w6&w7&128u)==0u){let excess=f32(here)-127.5;var sum=vec2f(0.0);var count=0.0;`,
    )
    .concat(
      `let scale=128.0/count;wgB[idx]=packSeed(i32(round(sum.x*scale)),i32(round(sum.y*scale)),true);}else{wgB[idx]=UNSEEDED_IN;}`,
    )
}

function buildTiledStep(
  inArr: 'wgA' | 'wgB',
  outArr: 'wgA' | 'wgB',
  inW: number,
  outW: number,
  outCount: number,
  step: number,
  offQ: number,
  threads: number,
): string {
  const outOff = step - 1
  return (
    `for(var idx=lid;idx<${outCount}u;idx+=${threads}u){` +
    `let sx=i32(idx%${outW}u);let sy=i32(idx/${outW}u);` +
    `let gx=baseX+sx-${outOff};let gy=baseY+sy-${outOff};` +
    `if(u32(gx)>=w||u32(gy)>=h){${outArr}[idx]=UNSEEDED_OUT;continue;}` +
    `let src=(sy+${step})*${inW}+(sx+${step});let here=${inArr}[src];let inside=(here&1u)!=0u;var bx=0;var by=0;var bd=0xffffffffu;` +
    `if((here|1u)!=UNSEEDED_IN){let hs=bitcast<i32>(here);bx=(hs<<16u)>>17u;by=hs>>16u;bd=u32(bx*bx+by*by);}` +
    `for(var dy=-1;dy<=1;dy++){let r=src+dy*${step * inW};let oy=dy*${offQ};` +
    `for(var dx=-1;dx<=1;dx++){if(dx!=0||dy!=0){let raw=${inArr}[r+dx*${step}];` +
    `if((raw|1u)!=UNSEEDED_IN){let rs=bitcast<i32>(raw);let cx=((rs<<16u)>>17u)+dx*${offQ};let cy=(rs>>16u)+oy;let d=u32(cx*cx+cy*cy);if(d<bd){bd=d;bx=cx;by=cy;}}}}}` +
    `${outArr}[idx]=select(packSeed(bx,by,inside),select(UNSEEDED_OUT,UNSEEDED_IN,inside),bd==0xffffffffu);}` +
    `workgroupBarrier();`
  )
}

function buildTiledStoreWgsl(workgroupSize: 8 | 16): string {
  const wg = `${workgroupSize},${workgroupSize}`
  const threads = workgroupSize * workgroupSize
  const aw = workgroupSize + 16
  const aCount = aw * aw
  const sw = workgroupSize + 14
  const sCount = sw * sw
  const w4 = workgroupSize + 6
  const n4 = w4 * w4
  const w2 = workgroupSize + 2
  const n2 = w2 * w2
  const lxExpr = aw === 32 ? 'idx&31u' : `idx%${aw}u`
  const lyExpr = aw === 32 ? 'idx>>5u' : `idx/${aw}u`
  return (
    `var<workgroup> wgA:array<u32,${aCount}>;var<workgroup> wgB:array<u32,${sCount}>;` +
    `var<workgroup> tileFlags:atomic<u32>;var<workgroup> tileFlagsUniform:u32;\n` +
    `@compute @workgroup_size(${wg}) fn tiledStoreMain(@builtin(global_invocation_id) id:vec3u,@builtin(workgroup_id) wid:vec3u,@builtin(local_invocation_index) lid:u32){\n` +
    `let w=u32(params.width);let h=u32(params.height);let st=params.stride;` +
    `let baseX=i32(wid.x)*${workgroupSize};let baseY=i32(wid.y)*${workgroupSize};var localFlags=0u;` +
    `for(var idx=lid;idx<${aCount}u;idx+=${threads}u){` +
    `let lx=i32(${lxExpr});let ly=i32(${lyExpr});let gx=baseX+lx-8;let gy=baseY+ly-8;var val=0x180u;` +
    `if(u32(gx)<w&&u32(gy)<h){let a=rasterWords[gy*st+gx]>>24u;val=a;localFlags|=select(2u,1u,a>=128u);}` +
    `wgA[idx]=val;}` +
    `if(localFlags!=0u){atomicOr(&tileFlags,localFlags);}workgroupBarrier();` +
    `if(lid==0u){tileFlagsUniform=atomicLoad(&tileFlags);}let flags=workgroupUniformLoad(&tileFlagsUniform);` +
    `if(flags!=3u){if(id.x<w&&id.y<h){textureStore(outAtlas,vec2i(id.xy),vec4f(select(0.0,1.0,flags==1u),0.0,0.0,1.0));}return;}` +
    `for(var idx=lid;idx<${sCount}u;idx+=${threads}u){` +
    `let sx=i32(idx%${sw}u);let sy=i32(idx/${sw}u);let aIdx=(sy+1)*${aw}+(sx+1);let here=wgA[aIdx];` +
    `if((here^128u)>=128u){wgB[idx]=UNSEEDED_OUT;continue;}${buildTiledSeed(aw)}}workgroupBarrier();` +
    buildTiledStep('wgB', 'wgA', sw, w4, n4, 4, 512, threads) +
    buildTiledStep('wgA', 'wgB', w4, w2, n2, 2, 256, threads) +
    `if(id.x<w&&id.y<h){let lx=i32(id.x)-baseX;let ly=i32(id.y)-baseY;let src=(ly+1)*${w2}+(lx+1);` +
    `let here=wgB[src];let inside=(here&1u)!=0u;var bd=0xffffffffu;` +
    `if((here|1u)!=UNSEEDED_IN){let hs=bitcast<i32>(here);let bx=(hs<<16u)>>17u;let by=hs>>16u;bd=u32(bx*bx+by*by);}` +
    `for(var dy=-1;dy<=1;dy++){let r=src+dy*${w2};let oy=dy*128;` +
    `for(var dx=-1;dx<=1;dx++){if(dx!=0||dy!=0){let raw=wgB[r+dx];` +
    `if((raw|1u)!=UNSEEDED_IN){let rs=bitcast<i32>(raw);let cx=((rs<<16u)>>17u)+dx*128;let cy=(rs>>16u)+oy;let d=u32(cx*cx+cy*cy);if(d<bd){bd=d;}}}}}` +
    `var encoded=select(0.0,1.0,inside);if(bd!=0xffffffffu){let dist=sqrt(f32(bd));let scale=params.invPxRange*select(-0.0078125,0.0078125,inside);encoded=clamp(fma(dist,scale,0.5),0.0,1.0);}` +
    `textureStore(outAtlas,vec2i(id.xy),vec4f(encoded,0.0,0.0,1.0));}}`
  )
}

/**
 * @internal Builds the WGSL atlas passes for a given compute workgroup dimension (`8` for
 * 128-invocation compatibility mode, `16` for 256-invocation core devices) and output tier:
 * - Core WebGPU 1.0 (`directStore = false`): `seedMain` + `jumpMain` over 4-byte packed
 *   fixed-point relative seeds (`u32`, `1/128` texel precision in `s15` + `s16` + 1-bit inside
 *   flag, halving seed storage traffic vs `vec2f`), followed by `fullscreenVert` + `resolveFrag`
 *   into an `r8unorm` render target.
 * - Optional `'texture-formats-tier1'` (`directStore = true`): replaces the final `step = 1`
 *   jump write + render pass with `jumpStoreMain`, writing the resolved distance directly into
 *   `texture_storage_2d<r8unorm, write>` inside the compute pass.
 *
 * Neighbours are visited in identical row-major order on interior and boundary paths alike so
 * ties and sums remain deterministic across devices and workgroup sizes.
 */
export function buildJfaWgsl(workgroupSize: 8 | 16, directStore: boolean): string {
  const wg = `${workgroupSize},${workgroupSize}`
  const coordHeader =
    'let w=u32(params.width);let h=u32(params.height);if(id.x>=w||id.y>=h){return;}' +
    'let x=i32(id.x);let y=i32(id.y);let wi=params.width;let hi=params.height;'
  return (
    `struct Params{width:i32,height:i32,stride:i32,invPxRange:f32}\n` +
    `@group(0) @binding(0) var<uniform> params:Params;\n` +
    `@group(0) @binding(1) var<storage,read> rasterWords:array<u32>;\n` +
    `@group(0) @binding(1) var<storage,read> inputSeeds:array<u32>;\n` +
    `@group(0) @binding(2) var<storage,read_write> outputSeeds:array<u32>;\n` +
    (directStore
      ? '@group(0) @binding(2) var outAtlas:texture_storage_2d<r8unorm, write>;\n'
      : '') +
    `const UNSEEDED_OUT:u32=0x7ffffffeu;\nconst UNSEEDED_IN:u32=0x7fffffffu;\n` +
    `fn packSeed(qx:i32,qy:i32,inside:bool)->u32{return(u32(qy)<<16u)|((u32(qx)&0x7fffu)<<1u)|select(0u,1u,inside);}\n` +
    `@compute @workgroup_size(${wg}) fn seedMain(@builtin(global_invocation_id) id:vec3u){\n` +
    coordHeader +
    `let index=id.y*w+id.x;let st=params.stride;let word=rasterWords[y*st+x];` +
    `if(word<0x80000000u){outputSeeds[index]=UNSEEDED_OUT;return;}` +
    `var sum=vec2f(0.0);var count=0.0;` +
    `if(x>=1&&x+1<wi&&y>=1&&y+1<hi){` +
    `let r0=(y-1)*st+x;let r1=y*st+x;let r2=(y+1)*st+x;` +
    `let w0=rasterWords[r0-1];let w1=rasterWords[r0];let w2=rasterWords[r0+1];` +
    `let w3=rasterWords[r1-1];let w4=rasterWords[r1+1];` +
    `let w5=rasterWords[r2-1];let w6=rasterWords[r2];let w7=rasterWords[r2+1];` +
    `if((w0&w1&w2&w3&w4&w5&w6&w7)<0x80000000u){let here=word>>24u;let excess=f32(here)-127.5;${buildSeedBody()}}` +
    `}else{let here=word>>24u;let excess=f32(here)-127.5;` +
    `for(var dy=-1;dy<=1;dy++){let ny=y+dy;if(u32(ny)<h){let row=ny*st+x;` +
    `for(var dx=-1;dx<=1;dx++){if((dx!=0||dy!=0)&&u32(x+dx)<w){let nw=rasterWords[row+dx];` +
    `if(nw<0x80000000u){let c=excess/f32(here-(nw>>24u));sum+=vec2f(c*f32(dx),c*f32(dy));count+=1.0;}}}}}}` +
    `if(count>0.0){let scale=128.0/count;outputSeeds[index]=packSeed(i32(round(sum.x*scale)),i32(round(sum.y*scale)),true);}` +
    `else{outputSeeds[index]=UNSEEDED_IN;}}\n` +
    `@compute @workgroup_size(${wg}) fn jumpMain(@builtin(global_invocation_id) id:vec3u){\n` +
    coordHeader +
    `let index=y*wi+x;let here=inputSeeds[index];let inside=(here&1u)!=0u;var bestX=0;var bestY=0;var bestDist=0xffffffffu;` +
    `if((here|1u)!=UNSEEDED_IN){let hs=bitcast<i32>(here);bestX=(hs<<16u)>>17u;bestY=hs>>16u;bestDist=u32(bestX*bestX+bestY*bestY);}` +
    `let s=params.stride;let stepQ=s<<7u;${buildJumpBody('s', 'stepQ', true)}` +
    `if(bestDist==0xffffffffu){outputSeeds[index]=select(UNSEEDED_OUT,UNSEEDED_IN,inside);}` +
    `else{outputSeeds[index]=packSeed(bestX,bestY,inside);}}\n` +
    (directStore
      ? `@compute @workgroup_size(${wg}) fn jumpStoreMain(@builtin(global_invocation_id) id:vec3u){\n` +
        coordHeader +
        `let index=y*wi+x;let here=inputSeeds[index];let inside=(here&1u)!=0u;var bestDist=0xffffffffu;` +
        `if((here|1u)!=UNSEEDED_IN){let hs=bitcast<i32>(here);let bx=(hs<<16u)>>17u;let by=hs>>16u;bestDist=u32(bx*bx+by*by);}` +
        buildJumpBody('1', '128', false) +
        `var encoded=select(0.0,1.0,inside);` +
        `if(bestDist!=0xffffffffu){let dist=sqrt(f32(bestDist));let scale=params.invPxRange*select(-0.0078125,0.0078125,inside);encoded=clamp(fma(dist,scale,0.5),0.0,1.0);}` +
        `textureStore(outAtlas,vec2i(x,y),vec4f(encoded,0.0,0.0,1.0));}\n` +
        buildTiledStoreWgsl(workgroupSize)
      : `@vertex fn fullscreenVert(@builtin(vertex_index) vid:u32)->@builtin(position) vec4f{\n` +
        `let x=f32((vid<<1u)&2u);let y=f32(vid&2u);return vec4f(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);}\n` +
        `@fragment fn resolveFrag(@builtin(position) pos:vec4f)->@location(0) vec4f{\n` +
        `let pixel=vec2i(pos.xy);let raw=inputSeeds[pixel.y*params.width+pixel.x];let inside=(raw&1u)!=0u;` +
        `if((raw|1u)==UNSEEDED_IN){return vec4f(select(0.0,1.0,inside),0.0,0.0,1.0);}` +
        `let rs=bitcast<i32>(raw);let qx=(rs<<16u)>>17u;let qy=rs>>16u;` +
        `let dist=sqrt(f32(qx*qx+qy*qy));let scale=params.invPxRange*select(-0.0078125,0.0078125,inside);` +
        `return vec4f(clamp(fma(dist, scale, 0.5), 0.0, 1.0), 0.0, 0.0, 1.0);}`)
  )
}

/** @internal Default compatibility-mode (`8×8`, Core WebGPU 1.0) WGSL atlas shader. */
export const JFA_WGSL = buildJfaWgsl(8, false)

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
