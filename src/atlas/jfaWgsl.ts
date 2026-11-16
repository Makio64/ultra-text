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
  const wg = `${workgroupSize}, ${workgroupSize}`
  return /* wgsl */ `
struct Params {
  width: i32,
  height: i32,
  stride: i32,
  invPxRange: f32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> rasterWords: array<u32>;
@group(0) @binding(1) var<storage, read> inputSeeds: array<u32>;
@group(0) @binding(2) var<storage, read_write> outputSeeds: array<u32>;
${directStore ? '@group(0) @binding(2) var outAtlas: texture_storage_2d<r8unorm, write>;' : ''}

const UNSEEDED_OUT: u32 = 0x7ffffffeu;
const UNSEEDED_IN: u32 = 0x7fffffffu;

fn packSeed(qx: i32, qy: i32, inside: bool) -> u32 {
  return (u32(qy) << 16u) | ((u32(qx) & 0x7fffu) << 1u) | select(0u, 1u, inside);
}

@compute @workgroup_size(${wg})
fn seedMain(@builtin(global_invocation_id) id: vec3u) {
  let w = u32(params.width);
  let h = u32(params.height);
  if (id.x >= w || id.y >= h) {
    return;
  }
  let x = i32(id.x);
  let y = i32(id.y);
  let wi = params.width;
  let hi = params.height;
  let index = id.y * w + id.x;
  let st = params.stride;
  let word = rasterWords[y * st + x];
  if (word < 0x80000000u) {
    outputSeeds[index] = UNSEEDED_OUT;
    return;
  }
  let here = word >> 24u;
  let excess = f32(here) - 127.5;
  var sum = vec2f(0.0);
  var count = 0.0;
  if (x >= 1 && x + 1 < wi && y >= 1 && y + 1 < hi) {
    let r0 = (y - 1) * st + x;
    let r1 = y * st + x;
    let r2 = (y + 1) * st + x;
    let w0 = rasterWords[r0 - 1]; if (w0 < 0x80000000u) { let c = excess / f32(here - (w0 >> 24u)); sum += vec2f(-c, -c); count += 1.0; }
    let w1 = rasterWords[r0];     if (w1 < 0x80000000u) { let c = excess / f32(here - (w1 >> 24u)); sum.y -= c;           count += 1.0; }
    let w2 = rasterWords[r0 + 1]; if (w2 < 0x80000000u) { let c = excess / f32(here - (w2 >> 24u)); sum += vec2f(c, -c);  count += 1.0; }
    let w3 = rasterWords[r1 - 1]; if (w3 < 0x80000000u) { let c = excess / f32(here - (w3 >> 24u)); sum.x -= c;           count += 1.0; }
    let w4 = rasterWords[r1 + 1]; if (w4 < 0x80000000u) { let c = excess / f32(here - (w4 >> 24u)); sum.x += c;           count += 1.0; }
    let w5 = rasterWords[r2 - 1]; if (w5 < 0x80000000u) { let c = excess / f32(here - (w5 >> 24u)); sum += vec2f(-c, c);  count += 1.0; }
    let w6 = rasterWords[r2];     if (w6 < 0x80000000u) { let c = excess / f32(here - (w6 >> 24u)); sum.y += c;           count += 1.0; }
    let w7 = rasterWords[r2 + 1]; if (w7 < 0x80000000u) { let c = excess / f32(here - (w7 >> 24u)); sum += vec2f(c, c);   count += 1.0; }
  } else {
    for (var dy = -1; dy <= 1; dy++) {
      let ny = y + dy;
      if (u32(ny) < h) {
        let row = ny * st + x;
        for (var dx = -1; dx <= 1; dx++) {
          if ((dx != 0 || dy != 0) && u32(x + dx) < w) {
            let nw = rasterWords[row + dx];
            if (nw < 0x80000000u) {
              let crossing = excess / f32(here - (nw >> 24u));
              sum += vec2f(crossing * f32(dx), crossing * f32(dy));
              count += 1.0;
            }
          }
        }
      }
    }
  }
  if (count > 0.0) {
    let scale = 128.0 / count;
    outputSeeds[index] = packSeed(i32(round(sum.x * scale)), i32(round(sum.y * scale)), true);
  } else {
    outputSeeds[index] = UNSEEDED_IN;
  }
}

@compute @workgroup_size(${wg})
fn jumpMain(@builtin(global_invocation_id) id: vec3u) {
  let w = u32(params.width);
  let h = u32(params.height);
  if (id.x >= w || id.y >= h) {
    return;
  }
  let x = i32(id.x);
  let y = i32(id.y);
  let wi = params.width;
  let hi = params.height;
  let index = y * wi + x;
  let here = inputSeeds[index];
  let inside = (here & 1u) != 0u;
  var bestX = 0;
  var bestY = 0;
  var bestDist = 0xffffffffu;
  if ((here | 1u) != UNSEEDED_IN) {
    let hs = bitcast<i32>(here);
    bestX = (hs << 16u) >> 17u;
    bestY = hs >> 16u;
    bestDist = u32(bestX * bestX + bestY * bestY);
  }
  let s = params.stride;
  let stepQ = s << 7u;
  if (x >= s && x + s < wi && y >= s && y + s < hi) {
    let r0 = (y - s) * wi + x;
    let r1 = index;
    let r2 = (y + s) * wi + x;
    let n0 = inputSeeds[r0 - s]; if ((n0 | 1u) != UNSEEDED_IN) { let rs = bitcast<i32>(n0); let cx = ((rs << 16u) >> 17u) - stepQ; let cy = (rs >> 16u) - stepQ; let d = u32(cx * cx + cy * cy); if (d < bestDist) { bestDist = d; bestX = cx; bestY = cy; } }
    let n1 = inputSeeds[r0];     if ((n1 | 1u) != UNSEEDED_IN) { let rs = bitcast<i32>(n1); let cx = (rs << 16u) >> 17u;         let cy = (rs >> 16u) - stepQ; let d = u32(cx * cx + cy * cy); if (d < bestDist) { bestDist = d; bestX = cx; bestY = cy; } }
    let n2 = inputSeeds[r0 + s]; if ((n2 | 1u) != UNSEEDED_IN) { let rs = bitcast<i32>(n2); let cx = ((rs << 16u) >> 17u) + stepQ; let cy = (rs >> 16u) - stepQ; let d = u32(cx * cx + cy * cy); if (d < bestDist) { bestDist = d; bestX = cx; bestY = cy; } }
    let n3 = inputSeeds[r1 - s]; if ((n3 | 1u) != UNSEEDED_IN) { let rs = bitcast<i32>(n3); let cx = ((rs << 16u) >> 17u) - stepQ; let cy = rs >> 16u;           let d = u32(cx * cx + cy * cy); if (d < bestDist) { bestDist = d; bestX = cx; bestY = cy; } }
    let n4 = inputSeeds[r1 + s]; if ((n4 | 1u) != UNSEEDED_IN) { let rs = bitcast<i32>(n4); let cx = ((rs << 16u) >> 17u) + stepQ; let cy = rs >> 16u;           let d = u32(cx * cx + cy * cy); if (d < bestDist) { bestDist = d; bestX = cx; bestY = cy; } }
    let n5 = inputSeeds[r2 - s]; if ((n5 | 1u) != UNSEEDED_IN) { let rs = bitcast<i32>(n5); let cx = ((rs << 16u) >> 17u) - stepQ; let cy = (rs >> 16u) + stepQ; let d = u32(cx * cx + cy * cy); if (d < bestDist) { bestDist = d; bestX = cx; bestY = cy; } }
    let n6 = inputSeeds[r2];     if ((n6 | 1u) != UNSEEDED_IN) { let rs = bitcast<i32>(n6); let cx = (rs << 16u) >> 17u;         let cy = (rs >> 16u) + stepQ; let d = u32(cx * cx + cy * cy); if (d < bestDist) { bestDist = d; bestX = cx; bestY = cy; } }
    let n7 = inputSeeds[r2 + s]; if ((n7 | 1u) != UNSEEDED_IN) { let rs = bitcast<i32>(n7); let cx = ((rs << 16u) >> 17u) + stepQ; let cy = (rs >> 16u) + stepQ; let d = u32(cx * cx + cy * cy); if (d < bestDist) { bestDist = d; bestX = cx; bestY = cy; } }
  } else {
    for (var dy = -1; dy <= 1; dy++) {
      let ny = y + s * dy;
      if (u32(ny) < h) {
        let row = ny * wi;
        let offY = dy * stepQ;
        for (var dx = -1; dx <= 1; dx++) {
          let nx = x + s * dx;
          if ((dx != 0 || dy != 0) && u32(nx) < w) {
            let raw = inputSeeds[row + nx];
            if ((raw | 1u) != UNSEEDED_IN) {
              let rs = bitcast<i32>(raw);
              let cx = ((rs << 16u) >> 17u) + dx * stepQ;
              let cy = (rs >> 16u) + offY;
              let dist = u32(cx * cx + cy * cy);
              if (dist < bestDist) {
                bestDist = dist;
                bestX = cx;
                bestY = cy;
              }
            }
          }
        }
      }
    }
  }
  if (bestDist == 0xffffffffu) {
    outputSeeds[index] = select(UNSEEDED_OUT, UNSEEDED_IN, inside);
  } else {
    outputSeeds[index] = packSeed(bestX, bestY, inside);
  }
}
${
  directStore
    ? /* wgsl */ `
@compute @workgroup_size(${wg})
fn jumpStoreMain(@builtin(global_invocation_id) id: vec3u) {
  let w = u32(params.width);
  let h = u32(params.height);
  if (id.x >= w || id.y >= h) {
    return;
  }
  let x = i32(id.x);
  let y = i32(id.y);
  let wi = params.width;
  let hi = params.height;
  let index = y * wi + x;
  let here = inputSeeds[index];
  let inside = (here & 1u) != 0u;
  var bestDist = 0xffffffffu;
  if ((here | 1u) != UNSEEDED_IN) {
    let hs = bitcast<i32>(here);
    let bx = (hs << 16u) >> 17u;
    let by = hs >> 16u;
    bestDist = u32(bx * bx + by * by);
  }
  if (x >= 1 && x + 1 < wi && y >= 1 && y + 1 < hi) {
    let r0 = index - wi;
    let r2 = index + wi;
    let n0 = inputSeeds[r0 - 1];    if ((n0 | 1u) != UNSEEDED_IN) { let rs = bitcast<i32>(n0); let cx = ((rs << 16u) >> 17u) - 128; let cy = (rs >> 16u) - 128; let d = u32(cx * cx + cy * cy); if (d < bestDist) { bestDist = d; } }
    let n1 = inputSeeds[r0];        if ((n1 | 1u) != UNSEEDED_IN) { let rs = bitcast<i32>(n1); let cx = (rs << 16u) >> 17u;         let cy = (rs >> 16u) - 128; let d = u32(cx * cx + cy * cy); if (d < bestDist) { bestDist = d; } }
    let n2 = inputSeeds[r0 + 1];    if ((n2 | 1u) != UNSEEDED_IN) { let rs = bitcast<i32>(n2); let cx = ((rs << 16u) >> 17u) + 128; let cy = (rs >> 16u) - 128; let d = u32(cx * cx + cy * cy); if (d < bestDist) { bestDist = d; } }
    let n3 = inputSeeds[index - 1]; if ((n3 | 1u) != UNSEEDED_IN) { let rs = bitcast<i32>(n3); let cx = ((rs << 16u) >> 17u) - 128; let cy = rs >> 16u;         let d = u32(cx * cx + cy * cy); if (d < bestDist) { bestDist = d; } }
    let n4 = inputSeeds[index + 1]; if ((n4 | 1u) != UNSEEDED_IN) { let rs = bitcast<i32>(n4); let cx = ((rs << 16u) >> 17u) + 128; let cy = rs >> 16u;         let d = u32(cx * cx + cy * cy); if (d < bestDist) { bestDist = d; } }
    let n5 = inputSeeds[r2 - 1];    if ((n5 | 1u) != UNSEEDED_IN) { let rs = bitcast<i32>(n5); let cx = ((rs << 16u) >> 17u) - 128; let cy = (rs >> 16u) + 128; let d = u32(cx * cx + cy * cy); if (d < bestDist) { bestDist = d; } }
    let n6 = inputSeeds[r2];        if ((n6 | 1u) != UNSEEDED_IN) { let rs = bitcast<i32>(n6); let cx = (rs << 16u) >> 17u;         let cy = (rs >> 16u) + 128; let d = u32(cx * cx + cy * cy); if (d < bestDist) { bestDist = d; } }
    let n7 = inputSeeds[r2 + 1];    if ((n7 | 1u) != UNSEEDED_IN) { let rs = bitcast<i32>(n7); let cx = ((rs << 16u) >> 17u) + 128; let cy = (rs >> 16u) + 128; let d = u32(cx * cx + cy * cy); if (d < bestDist) { bestDist = d; } }
  } else {
    for (var dy = -1; dy <= 1; dy++) {
      let ny = y + dy;
      if (u32(ny) < h) {
        let row = ny * wi;
        let offY = dy * 128;
        for (var dx = -1; dx <= 1; dx++) {
          let nx = x + dx;
          if ((dx != 0 || dy != 0) && u32(nx) < w) {
            let raw = inputSeeds[row + nx];
            if ((raw | 1u) != UNSEEDED_IN) {
              let rs = bitcast<i32>(raw);
              let cx = ((rs << 16u) >> 17u) + dx * 128;
              let cy = (rs >> 16u) + offY;
              let dist = u32(cx * cx + cy * cy);
              if (dist < bestDist) {
                bestDist = dist;
              }
            }
          }
        }
      }
    }
  }
  var encoded = select(0.0, 1.0, inside);
  if (bestDist != 0xffffffffu) {
    let dist = sqrt(f32(bestDist));
    let scale = params.invPxRange * select(-0.0078125, 0.0078125, inside);
    encoded = clamp(fma(dist, scale, 0.5), 0.0, 1.0);
  }
  textureStore(outAtlas, vec2i(x, y), vec4f(encoded, 0.0, 0.0, 1.0));
}
`
    : /* wgsl */ `
@vertex
fn fullscreenVert(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4f {
  let x = f32((vid << 1u) & 2u);
  let y = f32(vid & 2u);
  return vec4f(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
}

@fragment
fn resolveFrag(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let pixel = vec2i(pos.xy);
  let raw = inputSeeds[pixel.y * params.width + pixel.x];
  let inside = (raw & 1u) != 0u;
  if ((raw | 1u) == UNSEEDED_IN) {
    return vec4f(select(0.0, 1.0, inside), 0.0, 0.0, 1.0);
  }
  let rs = bitcast<i32>(raw);
  let qx = (rs << 16u) >> 17u;
  let qy = rs >> 16u;
  let dist = sqrt(f32(qx * qx + qy * qy));
  let scale = params.invPxRange * select(-0.0078125, 0.0078125, inside);
  return vec4f(clamp(fma(dist, scale, 0.5), 0.0, 1.0), 0.0, 0.0, 1.0);
}
`
}
`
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
