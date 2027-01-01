// Source for the embedded module in cpuSmall.ts. Build with Clang 22 and wasm-ld.
// clang --target=wasm32 -O3 -ffp-contract=off -fno-delete-null-pointer-checks -msimd128 \
//   -nostdlib -Wl,--no-entry,-z,stack-size=0,--strip-all -Xlinker --import-memory=e,m \
//   cpuSmall.c -o cpuSmall.wasm
// base64 < cpuSmall.wasm
//
// Exact Gustavson seeds. A row contains the signed offset of the
// nearest seed at each x. SIMD lanes visit four neighbouring x coordinates together.
#include <wasm_simd128.h>
typedef unsigned char byte;

#define max(a, b) ((a) > (b) ? (a) : (b))
#define min(a, b) ((a) < (b) ? (a) : (b))
#define splat wasm_i32x4_splat
#define load wasm_v128_load
#define store wasm_v128_store
#define dot(a) wasm_i32x4_dot_i16x8(a, a)
#define select(a, b, m) wasm_v128_bitselect(a, b, m)
#define sqrtf __builtin_sqrtf
#define absf __builtin_fabsf
#define roundf __builtin_nearbyintf

static inline int alpha(int i) { return *(byte *)(4 * i + 3); }
static inline int offset(int x, int y) { return ((unsigned)x << 16) | (y & 65535); }
static inline float edge(float gx, float gy, float len, int a) {
  float ax = absf(gx), ay = absf(gy);
  float hi = max(ax, ay) / len, lo = min(ax, ay) / len;
  float t = a / 255.f, v = t < .5f ? t : 1 - t;
  if (v < lo * .5f / hi) {
    float d = .5f * (hi + lo) - sqrtf((2 * hi) * (lo * v));
    return t < .5f ? d : -d;
  }
  return (.5f - t) * hi;
}
__attribute__((export_name("e"))) void encode(int w, int h, int r, int maxD, float inv, int y) {
  int n = w * h, a = y * w;
  // The input starts at address zero. The second half holds squared distances.
  // Leave room for neighbours on both sides of the row even on unaligned spreads.
  int *dist = (int *)(n * 4);
  int *row = dist + n + 8;
  int lim = maxD * maxD;
  if (y == 0)
    for (int i = 0; i < n; i += 4)
      store(dist + i, splat(lim));
  if (y == h) {
    // All rows contributed their nearest edges. Reuse the RGBA input for the R8 field.
    for (int i = 0; i < n; i += 4) {
      v128_t d = wasm_f32x4_sqrt(wasm_f32x4_convert_i32x4(load(dist + i)));
      v128_t signedInv = select(wasm_f32x4_splat(inv), wasm_f32x4_splat(-inv),
                                wasm_i32x4_shr(load((int *)0 + i), 31));
      v128_t v = wasm_f32x4_add(wasm_f32x4_mul(d, signedInv), wasm_f32x4_splat(.5f));
      v = wasm_f32x4_add(wasm_f32x4_mul(v, wasm_f32x4_splat(255)), wasm_f32x4_splat(.5f));
      v = wasm_i16x8_narrow_i32x4(wasm_i32x4_trunc_sat_f32x4(v), splat(0));
      v = wasm_u8x16_narrow_i16x8(v, splat(0));
      wasm_v128_store32_lane((byte *)i, v, 0);
    }
    return;
  }
  const int up = y ? a - w : a, down = y < h - 1 ? a + w : a;
  for (int x = 0; x < w; x += 4)
    store(row + x, splat(0x40004000));
  for (int x = 0; x < w; x++) {
    int u = alpha(a + x);
    if (!u)
      continue;
    int l = x ? x - 1 : x, rt = x < w - 1 ? x + 1 : x;
    int ul = alpha(up + l), um = alpha(up + x), ur = alpha(up + rt);
    int ml = alpha(a + l), mr = alpha(a + rt);
    int dl = alpha(down + l), dm = alpha(down + x), dr = alpha(down + rt);
    int inside = u >= 128;
    if (inside ? (ul & um & ur & ml & mr & dl & dm & dr & 128)
               : !((ul | um | ur | ml | mr | dl | dm | dr) & 128))
      continue;
    // Only neighbours with strictly intermediate alpha are antialiased.
    int aa =
        ((ul + 1) | (um + 1) | (ur + 1) | (ml + 1) | (mr + 1) | (dl + 1) | (dm + 1) | (dr + 1)) &
        254;
    if (u == 255 && aa)
      continue;
    float gx = (ur - ul + dr - dl) + 1.41421356237f * (mr - ml);
    float gy = (dl - ul + dr - ur) + 1.41421356237f * (dm - um);
    float len = sqrtf(gx * gx + gy * gy), scale = 0;
    if (u < 255 && len >= 102)
      scale = (edge(gx, gy, len, u) * 128) / len;
    else if (!inside || aa)
      continue;
    else if (u == 255 && len > 0)
      scale = -64 / len;
    int dx = roundf(gx * scale), dy = roundf(gy * scale);
    // Four signed (x,y) pairs in 1/128 texel units. A strict comparison preserves
    // the leftmost seed on a tie, as in the original scalar patch encoder.
    v128_t p = wasm_i32x4_add(splat(offset(dx + r * 128, dy)),
                              wasm_i32x4_const(0, -128 * 65536, -256 * 65536, -384 * 65536));
    for (int i = x - r; i <= x + r; i += 4) {
      v128_t prev = load(row + i);
      store(row + i, select(p, prev, wasm_i32x4_lt(dot(p), dot(prev))));
      p = wasm_i32x4_sub(p, splat(512 * 65536));
    }
  }
  // Vertically spread the closest offset on each row to all rows within range.
  int top = max(0, y - r), bottom = min(h - 1, y + r);
  for (int x = 0; x < w; x += 4) {
    v128_t v = load(row + x);
    v128_t active = wasm_i32x4_lt(dot(v), splat(lim));
    // Exclude padding lanes on a partial vector. Adjacent rows share a stride of w texels.
    if (x + 4 > w)
      active = wasm_v128_and(active, wasm_i32x4_lt(wasm_i32x4_const(0, 1, 2, 3), splat(w - x)));
    if (!wasm_v128_any_true(active))
      continue;
    v = select(v, splat(0x40004000), active);
    v = wasm_i16x8_add(v, splat((y - top) * 128));
    for (int j = top * w + x; j <= bottom * w + x; j += w) {
      store(dist + j, wasm_i32x4_min(load(dist + j), dot(v)));
      v = wasm_i16x8_sub(v, splat(128));
    }
  }
}
