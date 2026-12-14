# Counter edits, first display and startup

Run from the repository root with the pinned Node and pnpm versions, a local Google Chrome installation and hardware WebGPU. The runner uses the built candidate in `dist/` and the JavaScript from an unpacked npm release of ultra-text 1.5.0. Both use the same Three.js installation and the repository's Noto Sans Regular test font.

```sh
pnpm install --frozen-lockfile
pnpm build
npm install --prefix reports/features/reference --ignore-scripts --no-package-lock --omit=peer ultra-text@1.5.0
node benchmarks/features/measure.js --baseline reports/features/reference/node_modules/ultra-text --adapter apple --smoke --out reports/features/smoke.json
node benchmarks/features/measure.js --baseline reports/features/reference/node_modules/ultra-text --adapter apple --out reports/features/mac.json
```

On Windows, pass the expected GPU vendor or model and, on a hybrid machine, the Windows adapter LUID understood by Chrome. Replace `$gpuLuid` with your local value in PowerShell. If Chrome already chooses the intended adapter, omit the LUID argument.

```powershell
node benchmarks/features/measure.js --baseline reports/features/reference/node_modules/ultra-text --adapter amd --luid=$gpuLuid --out reports/features/radeon.json
```

`--adapter` is a required case-insensitive substring of the WebGPU device's vendor, architecture, device ID or description. Chrome runs headless with `--enable-webgpu-developer-features` to expose additional adapter details. `--luid` forwards `--use-adapter-luid` to Chrome. Every renderer must use the same hardware device identity. A WebGL fallback, software adapter, wrong device or unexpected device change fails the run.

- `--baseline` accepts either the package directory or its `dist/` directory. Keep the package manifest alongside the build for version validation. The report fingerprints both JS trees before and after the run.
- The default runs `counters` and `display`. Set `--suite counters` or `--suite display` to run either alone. Use `--suite startup` to include the library import or `--suite warmup` to include font loading.
- `--atlas auto` uses the normal encoder policy. Use `--atlas gpu` or `--atlas cpu` to test a specific atlas encoder. Both render via WebGPU.
- `--rounds 12` is the default. Multiples of twelve balance the orders across both suites. `--smoke` runs abbreviated checks with a single measured round. Use the full run for performance comparisons.

## Counter edits

A 40 × 50 dashboard at 1280 × 720, DPR 1, displays 2,000 five-digit readings in a single `TextBatch`. The three arms use the 1.5.0 default, the candidate default and the candidate with `layout: 'tabular'`. Each reserves all ten digits via `extraGlyphs`. Every arm receives the same deterministic `setTexts` packets, generated outside the timed region. Each has a separate renderer, scene and batch. Setup timings are recorded once per arm in fixed order as context for interpreting ongoing costs.

| Edits per packet | Sampling | Packets per round |
| ---------------: | -------- | ----------------: |
|               20 | Standard |                 8 |
|               20 | High     |                 6 |
|              100 | Standard |                 6 |
|            2,000 | Standard |                 2 |

Round −1 warms all arms. The remaining rounds cycle through all six orders. Each round contributes its mean per packet to the summary. Raw per-packet numbers remain in `rows[].samples`. The benchmark requires the same atlas texture and geometry throughout, unchanged material quality and draw counts, and no atlas build during an update. It checks the initial frame and each round's last packet across all arms, and rejects repeated images between rounds.

## First display

Each trial uses a new browser context and initialized renderer, with the entry module and font loaded and source DOM laid out. The page displays either a 200-label HUD or a proportional paragraph with 1,085 visible glyphs. The four arms run in balanced order at standard quality. Every arm uses `observe: false`.

| Arm      | Work done in advance                                     | Foreground starts at                     |
| -------- | -------------------------------------------------------- | ---------------------------------------- |
| baseline | None                                                     | 1.5.0 `DomText.create`                   |
| default  | None                                                     | Candidate `DomText.create`               |
| prepared | `prepareSdfText`                                         | Creating a copy                          |
| compiled | Prepare, create a detached copy and await `compileAsync` | Attaching the existing copy to the scene |

Browser launch, renderer initialization, entry import, font loading and DOM setup are excluded. Deferred imports and pipeline creation during the measured calls are included. Fresh browser contexts can still share the Chrome process and driver caches.

## Startup including the library import

```sh
node benchmarks/features/measure.js --baseline reports/features/reference/node_modules/ultra-text --adapter apple --suite startup --rounds 24 --out reports/features/startup.json
```

This measures an app that already has a WebGPU renderer and loads Ultra Text on demand.
The same HUD and paragraph use the default `DomText.create` path in both builds. Each
round runs 1.5.0 and the candidate in separate fresh browser contexts. The order reverses
every round, so use an even number of rounds. `--smoke` runs just one pair per scene.

The timer starts immediately before the dynamic import of the public package entry.
The runner checks that the entry request began inside the measurement. The font,
source layout and Three.js WebGPU renderer are ready. The browser fetches the original
ES modules over loopback HTTP with `Cache-Control: no-store`, without bundling or
compression. The Chrome process and driver caches can be warm. The results describe
local module loading and first draw. Real network latency, a production bundler and
page startup can change the outcome.

| Metric                       | Starts at       | Ends at                        |
| ---------------------------- | --------------- | ------------------------------ |
| `importMs`                   | Import call     | Entry module evaluated         |
| `createMs`                   | Import resolved | Object added to scene          |
| `drawMs`                     | Import resolved | First draw complete on the GPU |
| `readyMs`                    | Import call     | Object added to scene          |
| `submittedMs`                | Import call     | `renderer.render` returned     |
| `foregroundMs` and `totalMs` | Import call     | First draw complete on the GPU |

Use `foregroundMs` for the full startup comparison. `drawMs` already includes `createMs`
and can be compared with the default `display` measurement. The two suites initialize
the renderer at different points relative to the import.

## GPU preparation during font loading

```sh
node benchmarks/features/measure.js --baseline reports/features/reference/node_modules/ultra-text --adapter apple --suite warmup --rounds 24 --out reports/features/warmup.json
```

Each trial starts with an initialized renderer and loaded entry module. All three arms
request the same Noto font over loopback HTTP, add it to the document and lay out the
same source. Only the candidate's `warm` arm calls
`DomText.prewarmGpu(renderer, { atlasMode: 'auto', quality: 'standard' })` immediately
after starting the font request. The two controls use ordinary `DomText.create` in
1.5.0 and the candidate. The `--atlas` value is passed to warmup and creation.

Compare `warm` with `default` to isolate the effect of early preparation. Use
`totalMs` for the full wait from starting the font load to GPU completion. This
includes the warmup call, loading the font and laying out the source. `prepareMs`
covers that work before creation. `foregroundMs` starts at creation. No artificial
delay or queue drain separates the font and text. Run multiples of six rounds to
balance every order. As in the other suites, reported speedups and wins use
`baseline` as the reference. `--smoke` runs a single round.

## Interpreting the report

Read only reports with `complete: true`. Times are elapsed milliseconds from `performance.now()`. A frame begins at the foreground start above, or at `setTexts` for counters.

- `readyMs` ends when the object is in the scene or the edit promise resolves.
- `submittedMs` ends when `renderer.render` returns.
- `foregroundMs` ends at `queue.onSubmittedWorkDone()`. It includes work on the main thread and waiting for GPU completion. It excludes display presentation.
- `prepareMs` and `compileMs` each include their own queue drain in the prepared and compiled display trials. `totalMs` measures from the first call through the final queue drain, including all preparation. Compare `totalMs` when an application has no lead time.
- Each case reports medians and nearest-rank p95s. `speedup` divides the baseline's median foreground time by the arm's median foreground time. `wins` counts paired rounds with a lower foreground time than the baseline after rounding the difference to the nearest nanosecond to discard floating-point noise. `totalSpeedup` uses the median full cost of each first-display arm. Medians are computed independently, so stage medians need not sum to the total median.

The runner verifies one visible text mesh, one text draw, the actual glyph instance count, material sampling quality, atlas encoder, dimensions, storage and renderer draw counts. Three's renderer count can include an output pass. An untimed redraw of each checked state supplies decoded RGBA pixels for exact SHA-256 comparison against the baseline on the same device. Empty images fail. The prepared arms additionally check that a second copy still renders identically after disposal of the first copy and owner. Browser errors and uncaptured WebGPU errors fail the run.

The untimed pixel checks copy the current WebGPU canvas texture into a buffer before
presentation. They remove row padding and normalize BGRA to RGBA before hashing.
This avoids a blank canvas readback observed with Canvas 2D on the Radeon 780M.
