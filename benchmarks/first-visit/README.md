# First-visit text payload

How many bytes does a WebGPU app add to ship one text renderer and its font assets? A fixed counter needs ten digits. The ecosystem suite's 1,000-glyph paragraph uses 49 distinct characters. An editable ASCII field can need all 95 printable characters. A bilingual field can also need the 66 uppercase and lowercase Russian letters, including Ё and ё.

Both engines get exactly the specified character set from the same Noto Sans Regular TTF. Ultra Text gets a WOFF2 subset. Three Blocks gets BMFont metrics and a tightly packed MSDF atlas. Each scene runs at the canonical 64 px/em with 8 px range and at 32 px/em with 4 px range for a lower-density display budget. Each bake uses the smaller of PNG and lossless WebP. The script verifies glyph coverage and checks that the decoded WebP agrees with the PNG byte for byte on all four channels.

The benchmark tree-shakes the public `DomText` entry and Three Blocks 1.0.0's `MSDFText` plus `parseMSDFFont` with the same production Vite build. The default counts the static JavaScript import closure and minified metrics as separate Brotli-compressed responses. WOFF2 and images use their encoded file sizes. Three.js is shared by both arms and excluded.

Use `--gpu` to count any additional JavaScript needed for standard-quality monochrome GPU atlas generation. The script counts each response once. Both measurements exclude application code, HTTP headers, optional features such as reflow, and device-specific fallback code. An automatic CPU atlas can load a different set of modules.

## Reproduce

Use the repository's Node and pnpm versions. Install FontTools with Brotli support for `pyftsubset`, and libwebp for `cwebp` and `dwebp`. From the repository root run

```sh
pnpm install --frozen-lockfile
pnpm build
npm install --prefix benchmarks/first-visit --legacy-peer-deps --ignore-scripts --no-package-lock --no-audit --no-fund
node benchmarks/first-visit/measure.js --gpu
```

The JSON includes both atlas encodings and both static renderer bundles. The optional `ultraGpu` section lists any extra JavaScript responses and a total per character set. Omit `--gpu` for the original output. An optional positional argument selects another built Ultra Text `dist` directory. For byte-for-byte comparisons, run both builds at the same path. Moving identical files changed the rebundled Brotli size by 97 B in an earlier run.

## Interpreting the scenarios

**Standalone** includes the renderer's code and its font assets for a scene with no page font. **Existing page font** assumes the exact WOFF2 is already loaded for HTML, so only additional assets count. **Fully cached** assumes every required asset has a fresh cache entry. Its additional response body bytes are zero for both arms. These scenarios measure delivery size. First-frame latency also depends on fetching, decoding, layout, atlas generation and rendering.

On 13 December 2026, the production Vite build of `DomText` measured **64,665 B** in the 1.6 candidate, down 7.6% from 69,947 B in 1.5.0. Both versions include GPU encoding and upload in one JavaScript entry. The static and GPU totals therefore match. Three Blocks measured 4,498 B before font assets. Runs used Node 22.23.2, Vite 8.4.1, FontTools 4.51.0 and libwebp 1.6.0 on macOS arm64.

| Available characters             | Ultra GPU + WOFF2 | Ultra GPU with page font | Three Blocks at 64 px/em | Three Blocks at 32 px/em |
| -------------------------------- | ----------------: | -----------------------: | -----------------------: | -----------------------: |
| Numeric counter (10)             |          69,653 B |                 64,665 B |                 17,914 B |                 11,030 B |
| Fixed paragraph (49)             |          72,533 B |                 64,665 B |                 55,268 B |                 28,377 B |
| Printable ASCII UI (95)          |          75,929 B |                 64,665 B |                 97,073 B |                 50,086 B |
| ASCII and Russian alphabet (161) |          79,553 B |                 64,665 B |                156,518 B |                 78,807 B |

Three Blocks ships fewer bytes for the counter and fixed paragraph at both atlas densities. For printable ASCII and the bilingual field, Ultra Text with GPU encoding ships fewer bytes than the 64 px/em bake. The 32 px/em bake is smaller in both standalone cases. For the bilingual field, that advantage is just 746 B. With the exact WOFF2 cached, Ultra Text adds 64,665 B versus 78,807 B for the lower-density bake. Atlas encoding also matters. For the paragraph at 64 px/em, lossless WebP takes 49,502 B and the baker’s PNG takes 99,703 B.

### Mac request trace

Chrome 158.0.8127.108 on the Apple M3 Max used the GPU for all four character sets with automatic or forced GPU encoding. Each of the 16 checks across both builds fetched one library response. With forced CPU encoding, the first three sets needed 71,672 B of JavaScript in 1.6 and 76,950 B in 1.5.0. The bilingual field needed 73,438 B and 78,722 B respectively. All totals exclude Three.js and the font.

### Earlier Mac request trace

An earlier 1.6 candidate shipped a 60,963 B static entry, a 3,228 B GPU encoder and 2,789 B of upload code. Chrome 158.0.8127.108 on an Apple M3 Max with Three r187 requested all three files for all four character sets with automatic and forced GPU atlas generation. Their combined Brotli size was 66,980 B. The current single entry saves 2,315 B on that GPU path and adds 3,702 B to the earlier static entry.

### Windows request trace

On 13 December 2026, Chrome 158.0.8127.108 on Windows 11 used the Radeon 780M
to render both versions through WebGPU. With `atlasMode: 'auto'`, the first three
scenes requested the entry and two CPU atlas modules. The bilingual field used the
GPU encoder in the entry. Each row compares one trace per build. The JavaScript
sizes are the sum of the individual Brotli-compressed responses requested through
the first image check. The final column adds the corresponding WOFF2.

| Available characters             | Encoder | 1.5.0 JS | Candidate JS | Candidate JS + WOFF2 |
| -------------------------------- | ------- | -------: | -----------: | -------------------: |
| Numeric counter (10)             | CPU     | 76,950 B |     71,672 B |             76,660 B |
| Fixed paragraph (49)             | CPU     | 76,950 B |     71,672 B |             79,540 B |
| Printable ASCII UI (95)          | CPU     | 76,950 B |     71,672 B |             82,936 B |
| ASCII and Russian alphabet (161) | GPU     | 69,947 B |     64,665 B |             79,553 B |

The [24 request traces](../results/radeon-first-visit.csv) include forced CPU and
GPU runs. The forced CPU bilingual case also requested the CPU worker module.
No trace included the incremental snapshot module. Eligible text schedules that
background work 100 ms after the first build, so a longer capture can include it.

An earlier comparison on 8 December measured 59,802 B for Ultra Text 1.3.0 (`5503f48`) and 58,776 B for that day's build at a fixed path. Those figures cover the static entry only.
