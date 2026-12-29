# ultra-text performance measurements

For the r188 rendering checks, see [Chinese, Japanese and Thai on iPhone and Windows](./languages/README.md).

13 December 2026, Japan time. Both desktops ran Three.js r187 in Chrome 158.0.8127.108.
We repeated both desktop comparisons with npm 1.5.0 and [checked first draw on iPhone](#iphone-first-draw-with-vite). Compare rows from the same machine, workload and method.

| Host     | System                                | GPU                               |
| -------- | ------------------------------------- | --------------------------------- |
| `mac`    | macOS 27.2.1, Node 22.23.2            | Apple M3 Max, Metal               |
| `radeon` | Windows 11, Ryzen 7 250, Node 24.22.3 | Radeon 780M, driver 32.0.31056.16 |

## Changes since 1.5.0

[Run the public comparison](features/README.md) or [inspect the timings](results/features.csv).
The reference comes from npm. These tests use a 1280 × 720 surface at DPR 1, with the entry
module and font loaded. Each row covers 12 rounds. The counter measurements average the
updates in each round before calculating percentiles. The p95 is the slowest round with this
sample count. The last column counts how often the foreground wait was shorter than the
corresponding 1.5.0 round. Both desktop runs round paired differences to
the nearest nanosecond before counting wins so equal browser ticks count as ties.
A blank cell means the measurement does not apply.

For edits, `ready_ms` ends when `setTexts` resolves. For first display, it ends when the
object joins the scene. `median_ms` and `p95_ms` include rendering through GPU completion.
`total_ms` includes any advance preparation and compilation. Each column uses its own
distribution, so adding medians can give a different answer.

### Checking the default path

The [24-round repeat](results/repeat.csv) used the same workloads, build hashes and
settings as the 12-round trial. Reproduce it by adding `--rounds 24` with a fresh output
path. Compare times within each run, since machine load varied. `paired_change_ms` is
the median of the differences from 1.5.0 **within each round**. A positive value means
the candidate took longer. The approximate 95% intervals resample those paired changes
10,000 times with replacement (percentile bootstrap, seed 160). They describe variation
within a run and cannot remove systematic background load.

On the Mac, the paired median change through GPU completion was −0.60 (−1.20 to +0.10) ms
for the HUD and +0.05 (−0.40 to +0.60) ms for the paragraph. On the Radeon the
changes were −1.45 (−2.10 to +1.40) ms and +1.40 (−0.45 to +2.50) ms respectively.
The 100-label edit changed by −0.08 (−0.47 to +0.65) ms. All six Radeon default
workloads had intervals that included zero. Small regressions remain possible.

The Radeon also matched all 103 reference images from 1.5.0. There were 49 WebGPU
captures at 640 CSS px and DPR 1, 49 at 360 CSS px and DPR 2, and five WebGL2
fallback captures at 360 CSS px and DPR 1. Both APIs reported the Radeon 780M.

Both desktop CSVs and the current desktop and iPhone startup and warmup tests use
`cd214a6fc2d72374fc8973c7329566260b43ad9b7b8a284c71ca19f0e2506d14`.
The separate [library comparisons](#library-comparisons) use the earlier candidate
`c60600d9b4a6b8b101599e06d75682c76c59cfc2d53a7a88d1d2588ad37974ab`.
The 1.5.0 baseline was
`12076d82fd705425428f02a798d8897aefefaf1c43d19c1745c18c360206ee0f`.
The [runner](features/measure.js) hashes the sorted relative paths and file contents
of all JavaScript files in each distribution, before and after testing.

### Radeon counter follow-up

The 2,000-edit default p95 was higher than 1.5.0 in the 12- and 24-round runs
by 13.70 ms and 6.60 ms. We repeated all four workloads for 120 rounds. The
2,000-edit gap reversed, and the 20-edit standard p95 increased by 1.04 ms.
The [counter results](results/radeon-counters.csv) keep the 12-, 24- and
120-round measurements separate. The table shows the 120-round follow-up.

| Edits and quality | 1.5.0 | Default | Tabular | Default paired change (95% interval) | Default p95 change (95% interval) |
| ----------------- | ----: | ------: | ------: | -----------------------------------: | --------------------------------: |
| 20, standard      | 11.64 |   11.56 |    3.81 |                0.00 (−0.20 to +0.14) |            +1.04 (−2.11 to +2.09) |
| 20, high          | 11.60 |   11.53 |    3.88 |               −0.01 (−0.12 to +0.15) |            +0.10 (−4.88 to +4.92) |
| 100, standard     | 14.69 |   14.59 |    5.16 |               +0.03 (−0.18 to +0.30) |            −0.22 (−3.88 to +2.30) |
| 2,000, standard   | 87.45 |   86.93 |   30.00 |               −0.55 (−2.40 to +1.95) |           −6.15 (−18.80 to +8.95) |

Times are milliseconds per update through GPU completion. Each observation is a
round's mean over its packets. The three version columns show medians. Both
changes compare the default with 1.5.0. For the p95 difference, we resampled
whole pairs 10,000 times and subtracted the two nearest-rank p95 values in
each sample. Both default intervals included zero for every row. Tabular layout
was faster than 1.5.0 in all 480 comparisons in the 120-round run.

To reproduce the 120-round run, add `--suite counters --rounds 120` to the
[Windows command](features/README.md).

#### Sensitivity to execution order

We ran the 20-edit standard-quality case in three separate 480-round sessions. Each block of
six rounds used every order of the three implementations once. We kept the setup,
warmup, edits and rendering checks identical. The table compares the 1.6 default
with 1.5.0 in milliseconds. To account for the repeating order, the 95% intervals
resample 80 complete six-round blocks with replacement 10,000 times (seed 160).

| Order            | 1.5.0 p95 | Default p95 | p95 change (95% interval) | Paired median change (95% interval) |
| ---------------- | --------: | ----------: | ------------------------: | ----------------------------------: |
| Original cycle   |     13.73 |       16.74 |    +3.01 (+2.03 to +3.40) |              +0.14 (+0.01 to +0.23) |
| Versions swapped |     16.43 |       12.74 |    −3.69 (−3.94 to −3.28) |              −0.10 (−0.16 to −0.01) |
| Shuffled blocks  |     15.78 |       15.69 |    −0.09 (−0.60 to +0.85) |              +0.05 (−0.06 to +0.11) |

In the original cycle, 41 of the 44 candidate rounds above 16 ms fell in the fifth
round of a block. Swapping the two versions reversed the p95 difference. In that run,
54 of 57 baseline rounds above 16 ms fell in the fourth round. The spikes included time
in `setTexts` and time waiting for the GPU queue after submission. Both intervals
included zero after shuffling. These runs show sensitivity to execution order.
They do not isolate a consistent slowdown in the library.

See the [summaries](results/radeon-orders.csv) and [per-round timings](results/radeon-rounds.csv).
The per-round data records the order of 1.5.0 (`B`), the 1.6 default (`D`) and tabular layout
(`T`). The three times for each implementation start at the update and end at
`setTexts` resolution, render submission and GPU completion respectively.
Each is the mean of eight updates. The p95 is the 456th of 480 sorted round means.

To replay a session, use the first case of `--suite counters --rounds 480` and
the recorded order for each measured round in [the trial loop](features/trial.js).
The original cycle was `BDT DTB TBD TDB DBT BTD`. The swapped session exchanged
`B` and `D` in that cycle. For the shuffled session, we copied the original list
at the start of each block and shuffled it with one Python `random.Random(160)`
generator shared across blocks.

### Mac startup including import

The [48-round startup trial](results/mac-startup.csv) starts immediately before
importing the public entry and ends at GPU completion. Three.js, the renderer, font
and source layout are ready. Each pair alternates order in fresh Chrome contexts on
the M3 Max. Chrome requests the original ES modules from a local HTTP server without
compression or HTTP caching. Browser and driver caches can persist. This measures
loading Ultra Text into a running app. Network and bundler choices can change the result.

| Scene        | Stage                         | 1.5.0 (ms) | Candidate (ms) | Paired change in ms (95% interval) |
| ------------ | ----------------------------- | ---------: | -------------: | ---------------------------------: |
| 200 labels   | Import                        |      10.10 |          10.40 |             +0.25 (−0.10 to +0.60) |
| 200 labels   | Creation after import         |       7.75 |           7.80 |              0.00 (−0.10 to +0.10) |
| 200 labels   | Import through GPU completion |      36.00 |          36.50 |             +0.35 (−0.40 to +1.10) |
| 1,085 glyphs | Import                        |       9.55 |           9.90 |              +0.20 (0.00 to +0.65) |
| 1,085 glyphs | Creation after import         |       6.60 |           6.60 |              0.00 (−0.10 to +0.10) |
| 1,085 glyphs | Import through GPU completion |      35.40 |          36.10 |              +0.75 (0.00 to +1.10) |

In the CSV, `draw_ms` includes creation and rendering
after import, and `frame_ms` includes the import. Each median is calculated separately.

A second [48-round trial with Vite](results/mac-vite.csv) served the exact production
entries used on the iPhone over the same local HTTP server. Both builds requested one
library file per trial. Each scene matched the original ES modules pixel for pixel.
The runs used separate Chrome sessions, so compare versions within each table.

| Scene        | Stage                         | 1.5.0 (ms) | Candidate (ms) | Paired change in ms (95% interval) |
| ------------ | ----------------------------- | ---------: | -------------: | ---------------------------------: |
| 200 labels   | Import                        |       7.35 |           7.10 |             −0.30 (−0.50 to −0.10) |
| 200 labels   | Import through GPU completion |      42.60 |          42.40 |             +0.10 (−0.40 to +0.50) |
| 1,085 glyphs | Import                        |       7.15 |           7.15 |             −0.30 (−0.40 to −0.10) |
| 1,085 glyphs | Import through GPU completion |      40.60 |          40.10 |             −0.40 (−0.80 to −0.10) |

### Mac warmup during font loading

The [24-round warmup trial](results/mac-warmup.csv) starts with the entry and renderer
ready. It compares the same candidate with and without
`DomText.prewarmGpu(renderer, { atlasMode: 'auto' })` immediately after starting the font
request. A third arm runs the default 1.5.0 build. All six orders ran four times per scene.
All three used GPU atlas generation and matched pixels, glyph counts and sampling quality.

| Scene        | Stage                               | Default (ms) | Warm (ms) | Warm minus default in ms (95% interval) |
| ------------ | ----------------------------------- | -----------: | --------: | --------------------------------------: |
| 200 labels   | Creation                            |         9.05 |      8.15 |                  −0.80 (−1.00 to −0.60) |
| 200 labels   | Creation through GPU completion     |        27.80 |     26.55 |                  −1.10 (−1.20 to −0.70) |
| 200 labels   | Font request through GPU completion |        34.05 |     33.25 |                  −0.50 (−1.00 to −0.10) |
| 1,085 glyphs | Creation                            |         6.65 |      6.10 |                  −0.60 (−0.70 to −0.30) |
| 1,085 glyphs | Creation through GPU completion     |        26.65 |     25.75 |                  −0.75 (−1.30 to −0.50) |
| 1,085 glyphs | Font request through GPU completion |        32.30 |     31.95 |                  −0.25 (−0.90 to +0.10) |

Warmup shortened creation in 24 of 24 HUD rounds and 18 of 24 paragraph rounds.
Here `frame_ms` starts at creation and `total_ms`
includes font loading, layout and any warmup. See the [runner guide](features/README.md)
for commands and timing boundaries.

### Radeon 780M startup

On Windows we pinned Chrome to the Radeon 780M using its adapter LUID. The standard
scenes used CPU atlas generation with `atlasMode: 'auto'`. High-quality counters
used the GPU. Both paths rendered with WebGPU. A second smoke test without WebGPU
developer features exposed only AMD and RDNA 3. It chose the same encoders and
matched the original frame hashes.

Each row covers 24 pairs in fresh Chrome contexts, alternating the order of the
builds. As in the Mac startup trials, the font, source DOM and renderer were ready.
The timer runs from library import through first draw and GPU queue completion.
The [original modules](results/radeon-startup.csv) and the production Vite bundles
with [automatic](results/radeon-vite.csv) or [forced GPU](results/radeon-vite-gpu.csv)
encoding ran in separate sessions over loopback HTTP without compression or HTTP
caching. Compare versions within a row. Each version column reports its own median.
The final column uses the median of the differences within pairs.

| Scene        | Build and encoder      | 1.5.0 (ms) | Candidate (ms) | Paired change in ms (95% interval) |
| ------------ | ---------------------- | ---------: | -------------: | ---------------------------------: |
| 200 labels   | ES modules, auto (CPU) |     112.15 |         111.20 |             +0.45 (−3.90 to +2.40) |
| 1,085 glyphs | ES modules, auto (CPU) |     108.50 |         109.35 |             +1.10 (−0.40 to +3.70) |
| 200 labels   | Vite, auto (CPU)       |     101.00 |         100.45 |             −0.40 (−3.00 to +2.00) |
| 1,085 glyphs | Vite, auto (CPU)       |      99.85 |          98.45 |             −0.10 (−2.40 to +2.10) |
| 200 labels   | Vite, GPU              |     145.50 |         146.05 |             −0.45 (−6.10 to +2.50) |
| 1,085 glyphs | Vite, GPU              |     144.90 |         143.90 |             −0.65 (−3.10 to +0.55) |

Both versions produced identical pixels for each scene and encoder. The automatic
Vite trials requested the entry and two CPU modules. The GPU trials requested
only the entry. See the [Windows request traces](first-visit/README.md#windows-request-trace)
for compressed sizes.

The [font-loading test](results/radeon-warmup.csv) started with the entry loaded
and ran all six orders four times per scene. From the font request through GPU
completion, the default change from 1.5.0 was −0.55 (−3.70 to +1.00) ms for the
HUD and −0.85 (−2.05 to +0.90) ms for the paragraph. Calling `prewarmGpu` with
automatic selection skips GPU preparation on this CPU path. Compared with the
candidate without the call, the changes were −1.10 (−2.60 to +2.30) ms and
−0.45 (−1.70 to +0.70) ms respectively.

### iPhone first draw with Vite

Safari 26.6.2 on a physical iPhone 12 Pro Max ran the same 1280 × 720 scenes on
Apple WebGPU with Three.js r187. The app had already initialized its renderer.
The [production bundles](first-visit/README.md) used one library response each.
The 1.6 entry includes GPU encoding and upload. A previous split build needed
two more responses after import, adding a paired median 9 ms for the HUD and
10 ms for the paragraph when the entry and font were ready.

Each [timing](results/iphone-vite.csv) used a fresh iframe, unique library and font
URLs, and gzip over local HTTPS. Three.js could be cached. The first run interleaved
24 rounds of startup, first display and font loading. Because of variation in network
latency, a second run added 72 rounds of startup only. Both runs reversed version
order each round. The table includes all samples. Data transfer on other networks
may change these results.

The reference is 1.5.0 and the comparison is 1.6. The last two rows compare 1.6
with and without starting GPU preparation alongside the font request. Their timers
start once the font and DOM are ready. All times are milliseconds. The final column
uses paired differences and the same 95% bootstrap intervals as the Mac results.

| Scene        | Measurement                               | Pairs | Reference | Compared | Paired change (95% interval) |
| ------------ | ----------------------------------------- | ----: | --------: | -------: | ---------------------------: |
| 200 labels   | Import through GPU completion             |    96 |        58 |       59 |                 0 (−3 to +2) |
| 1,085 glyphs | Import through GPU completion             |    96 |        57 |       57 |              +1.5 (−1 to +3) |
| 200 labels   | After import through GPU completion       |    96 |        25 |       25 |                  0 (0 to +1) |
| 1,085 glyphs | After import through GPU completion       |    96 |        23 |       23 |                 −1 (−1 to 0) |
| 200 labels   | Entry and font ready                      |    24 |      33.5 |     33.5 |                 0 (−1 to +1) |
| 1,085 glyphs | Entry and font ready                      |    24 |        30 |       29 |              −0.5 (−3 to +1) |
| 200 labels   | With early GPU preparation vs default 1.6 |    24 |        34 |       29 |              −6.5 (−9 to −3) |
| 1,085 glyphs | With early GPU preparation vs default 1.6 |    24 |      29.5 |       24 |              −5.5 (−8 to −4) |

All 624 production trials preserved the reference pixels, one text draw and GPU
atlas selection. The comparison uses an untimed redraw for pixel readback.
A separate 336-trial run with the original ES modules and the same scenes also
matched the reference pixels. With the entry and font ready, the paired change
in those unbundled trials was −1 ms for both scenes.

### Mac first draw after changing the GPU encoder load order

This earlier experiment isolates the loader change before the font and mipmap changes.
Its revised build was `918f92915a906129d5b4a50d85f8801807e1f4113bafba3b9526edc8dd91d37b`.

That earlier candidate started pipeline preparation immediately and requested the
encoder in a microtask before DOM capture resumed. The current candidate includes
the encoder in the initial import.

We ran a separate [48-round comparison](results/mac-first-draw.csv) on the M3 Max.
Each round used the same default first-display workload in three fresh browser contexts.
The `order` column identifies npm 1.5.0 (A), the earlier candidate (B) and the revised
candidate (C). Each of the six orders ran eight times per scene. The figures below
are medians in milliseconds. The final column pairs C with B within each round and
uses the same bootstrap method as the 24-round repeat.

| Scene        | Measured until | 1.5.0 | Earlier | Revised | Paired change vs earlier (95% interval) |
| ------------ | -------------- | ----: | ------: | ------: | --------------------------------------: |
| 200 labels   | Scene ready    |  9.75 |   10.60 |   10.05 |                  −0.50 (−0.80 to −0.35) |
| 200 labels   | GPU completion | 29.50 |   29.90 |   29.60 |                  −0.40 (−0.80 to +0.20) |
| 1,085 glyphs | Scene ready    |  6.90 |    7.75 |    7.30 |                  −0.60 (−0.70 to −0.40) |
| 1,085 glyphs | GPU completion | 27.05 |   27.35 |   27.20 |                   −0.60 (−0.90 to 0.00) |

At the precision shown in the CSV, setup improved in 41 of 48 HUD rounds and 37 of
48 paragraph rounds. The full frame results were less certain. Compared with 1.5.0, the revised build took a paired
median +0.15 ms for the HUD (−0.60 to +0.90 ms) and +0.45 ms for the paragraph
(−0.10 to +0.70 ms) through GPU completion. All three builds produced identical
pixels for each scene.

## Library comparisons

[Full results](results/ecosystem.csv) include the middle 50% of the samples alongside
each median. The [live font comparison](results/live.csv) starts all libraries with the
same Noto Sans Regular TTF. Both tests render at 1600 × 1200 CSS pixels, DPR 2, in
headless Chrome with Playwright 1.65.2. Troika uses WebGL2. The other implementations use
WebGPU. On Windows, Chrome selected the Radeon for both APIs via the adapter LUID.

The ecosystem and live measurements come from the separate showcase benchmark harness.
The harness is outside this public package. The commands below are for a checkout containing
that harness, the Noto fixtures, the candidate `dist/` and the pinned renderer. Run the
browser tests sequentially. On hybrid Windows machines, add `--gpu 780M --luid HIGH,LOW` to
the browser commands, replacing the name and the decimal adapter identifier with the
current values. In the live command, replace `--gpu "M3 Max"` instead of passing it twice.
The LUID may change after a reboot.

```sh
npm ci --prefix benchmarks/vs-ecosystem --ignore-scripts --legacy-peer-deps
node benchmarks/vs-ecosystem/payload.js --json
node benchmarks/vs-ecosystem/run.js --full --phases smoke,cold,update,relayout,steady,memory,zoom,scale,fidelity --out reports/full
node benchmarks/vs-ecosystem/break.js --out reports/stress
node benchmarks/vs-ecosystem/live-gpu.js --compare --gpu "M3 Max" --out reports/live
```

### Reading the results

- `P-flat` and `P-tilt` show a 1,000-glyph paragraph. `P-10k` scales to 10,000 glyphs.
  `D-160` uses 160 px display text. `L-hud` and `L-3d` each contain 200 labels.
- Cold trials use new browser contexts and a primed shader cache. `C1` includes loading
  the font or asset from a warm local HTTP cache. `C2` starts with it ready. Some libraries
  use precomputed atlases. Neither measurement represents a network download.
- `U1` edits ten letters using known glyphs. `U2` introduces an unseen letter.
  `U3` changes one HUD label. `width` cycles through 480, 720, 540 and 600 CSS px.
  These timings end at GPU completion. `U-reflow` approximates wrapping. `U-sdf` uses
  the browser layout and rebuilds.
- `frame` measures batch completion per frame. `CPU` measures submission. `GPU`
  reports the median GPU timestamp or timer query over 32 isolated frames per round,
  including the clear. These timings overlap. The duplicate `(A/A)` row measures noise.
- `resident` and `peak` estimate incremental allocation bytes after renderer setup,
  excluding driver padding. `draws` counts main rendering calls. These are single
  observations. Missing measurements are left out.
- In the live test, `first_ms` starts with an initialized renderer, includes the font,
  live glyph generation and the first GPU-complete draw. The test interleaves six rounds.
  `ultra-gpu` prewarms the encoder. The HUD uses a render bundle for ultra-text.

[Long paragraph edits](results/stress.csv) repeat each operation eight times on the
10,000-glyph scene. An edit or width change must visibly affect the image to qualify.
This also excludes ShapeGeometry's missing character result in the unseen-glyph test.

[Image comparisons](results/fidelity.csv) use Chrome's own rendering of the same text as
the reference. `breaks_matched` counts line endings within half an em of the reference
after correcting for spacing drift. Lower FLIP error is better. The aligned value
compares glyph shapes after matching line segments. Ink intersection over union is best
at 1. The weight column is the relative difference in total ink, with 0 for equal amounts.
The 1×, 10× and 100× rows zoom in on a separate text specimen.

### Implementations

| Row prefix | Implementation                                                       |
| ---------- | -------------------------------------------------------------------- |
| U          | ultra-text candidate with automatic atlas selection unless specified |
| T          | troika-three-text 0.53.1                                             |
| G          | @pmndrs/glyph 0.1.0                                                  |
| TB         | three-blocks 1.0.0                                                   |
| MU         | three-msdf-text-utils 1.5.0                                          |
| LE         | lettra 0.3.0                                                         |
| FG         | @foxglove/three-text 0.6.1                                           |
| TX         | three-text 0.6.5                                                     |
| SP         | three-spritetext 1.10.0                                              |
| C, X       | Three.js CanvasTexture and ShapeGeometry baselines                   |

`x200` means 200 individual objects. `U-lab-A` uses one DOM capture, `U-lab-3d` uses
200 meshes sharing an atlas and `U-lab-batch` uses one batched mesh. `-baked` restores a
saved atlas and `-resume` also restores layout. These use different inputs from the
in-memory preparation test. The engines differ in font processing, wrapping, antialiasing
and supported styles. Pixel equality checks compare versions of ultra-text with one another.

The `SP-sprite` 10,000-glyph case requested a 12,434 × 3,870 texture at its default
resolution. That exceeded the 8,192 pixel limit requested by the renderer. The table
omits that case and keeps the smaller ones. The Foxglove harness removes an unused
instance matrix and disables frustum culling to allow its label geometry to render
with Three.js r187.

## Measurement limits

The Mac was running other CPU and GPU jobs. Every retained steady-frame round crossed
the harness load threshold. The summary includes all eight rounds per scene after the
predefined retries. Both devices showed some variation above 5% between duplicate SDF
runs. Use the quartiles to judge variability and avoid treating small timing gaps as a
ranking. For release decisions, rerun the workloads on the intended hardware and scene.

The 10,000-glyph sprite test also caused a lost device in the Radeon session. Its
steady comparison required a separate run without that case. The other sprite rows
remain in the table. These exclusions affect the competitor comparisons only.

## Download cost

[Entry sizes](results/payload.csv) use Vite 8.4.1, production ES2022 and an external
Three.js. The ultra-text sizes use the revised build. The other libraries retain their
original measurements. Compressed sizes are in bytes. The JavaScript columns count static imports for
each entry. Optional chunks, Wasm, font files and atlas textures can change the first
render cost. See the [first-visit](first-visit/README.md) and
[dynamic text](dynamic-text/README.md) tests for application workloads.
