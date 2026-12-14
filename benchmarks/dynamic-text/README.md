# Dynamic text comparisons

## Moving labels on a live map

A vehicle tracker receives packed XYZ positions for 200 or 2,000 five-character callsigns. A tick moves one vehicle, 5% of the fleet in a contiguous shard, 5% spread across the batch, or the entire fleet. Each renderer owns one initialized batch with exactly the required label and glyph capacity.

From the repository root, with its pinned Node and pnpm versions:

```sh
pnpm install --frozen-lockfile
pnpm build:lib
npm install --prefix benchmarks/dynamic-text --legacy-peer-deps --ignore-scripts --no-package-lock --no-audit --no-fund
node benchmarks/dynamic-text/telemetry.js
```

The isolated package pins three-blocks 1.0.0. Both implementations resolve Three from the root installation. Append `--json` for the CPU model, Node version, Three revision, raw rounds, p50 and p95.

## What the numbers measure

- **µs/tick** measures CPU time spent applying already-decoded telemetry to render-ready Three.js transform attributes, including clearing consumed update ranges. Packet generation, batch setup, glyph layout, GPU calls and drawing occur outside the timing. Six warmup rounds precede 24 measured rounds. Each arm receives the same 120-tick packet sequence, alternating which arm runs first. Each round replays the sequence enough times to time at least 40,000 mutations, resetting both fleets to identical starting positions before each replay. Percentiles summarize the mean cost per tick of each round.
- **Bytes/tick** is the median transform upload size requested through Three r187's dirty attribute and update ranges. A dirty attribute with no specified ranges requests a full upload. An independent shadow buffer applies only the requested ranges and checks the resulting XYZ of every vehicle, including those that stood still, after every tick. This is a byte count. It does not measure GPU latency or total frame time.
- **Workload parity** uses identical fixed-width metrics, glyph counts, world-space translations and fixed label content. Ultra Text uses a reused placement for one vehicle. Its bulk position API takes a start index for a contiguous group and an index array for a scattered group. Three-blocks uses its public per-member matrix setter with one reused matrix. Both operate on the same precomputed numeric inputs. Sparse scatter and contiguous updates are reported separately because some algorithms merge changes across untouched slots.

## Sample results

On 13 December 2026, the 1.6 candidate and Three Blocks 1.0.0 ran on an Apple M3 Max with macOS arm64, Node 22.23.2 and Three r187. The table combines two launches for 48 measured rounds per row. Each five-character label contributes five glyphs.

| Fleet | Labels moved per tick | Ultra Text CPU (µs) | Three Blocks CPU (µs) | Ultra Text upload (B) | Three Blocks upload (B) |
| ----: | --------------------- | ------------------: | --------------------: | --------------------: | ----------------------: |
|   200 | One                   |               0.095 |                 0.037 |                    12 |                  12,800 |
|   200 | 10 contiguous         |               0.142 |                 0.124 |                   320 |                  12,800 |
|   200 | 10 scattered          |               0.200 |                 0.122 |                 5,804 |                  12,800 |
|   200 | All 200               |               0.841 |                 2.003 |                 6,400 |                  12,800 |
| 2,000 | One                   |               0.101 |                 0.041 |                    12 |                 128,000 |
| 2,000 | 100 contiguous        |               0.452 |                 1.131 |                 3,200 |                 128,000 |
| 2,000 | 100 scattered         |               0.868 |                 1.142 |                62,124 |                 128,000 |
| 2,000 | All 2,000             |               6.925 |                21.992 |                64,000 |                 128,000 |

Three Blocks used less CPU for a single move and for moving ten labels in a fleet of 200. Ultra Text used less CPU for the larger packets and requested fewer upload bytes in all eight cases. With scattered moves, Ultra Text’s single upload range also covers unchanged labels between the first and last edit. The same checks against Ultra Text 1.5.0 returned identical upload sizes.

## Resizing a split pane

After the setup above, build the browser benchmark and open the resulting `reports/dynamic-text/reflow.html` in Chrome.

```sh
node benchmarks/dynamic-text/build-reflow.js
```

The benchmark resizes a left-aligned, fixed-pitch paragraph containing 1,000 or 10,000 visible glyphs. A continuous drag takes 128 small steps out and back. A separate sequence jumps between four widths that change the wrapping. Before timing, it checks how far each glyph moved against browser DOM ranges at every tested width, within 0.25 CSS pixels.

Each arm starts with its paragraph, font metrics and geometry ready. The page reports CPU microseconds per width change for `DomText.reflow(width)` and Three Blocks' `maxWidth` setter plus its deferred geometry update. Four warmup rounds precede eight measured rounds in alternating order. GPU submission, drawing and the DOM checks occur outside the timed section.

On the same Apple M3 Max, Chrome 158.0.8127.108 measured the following CPU costs. Each timing sample repeats the full sequence for at least 128 width changes and 10 ms, so the fastest cases span many ticks of the browser clock.

| Glyphs | Width changes | Ultra Text 1.5.0 (µs/change) | Ultra Text 1.6 candidate (µs/change) | Three Blocks (µs/change) |
| -----: | ------------- | ---------------------------: | -----------------------------------: | -----------------------: |
|  1,000 | Drag          |                         0.80 |                                 0.84 |                      184 |
|  1,000 | Jumps         |                         4.78 |                                 4.88 |                      189 |
| 10,000 | Drag          |                         4.68 |                                 4.45 |                    1,798 |
| 10,000 | Jumps         |                        42.97 |                                45.90 |                    1,845 |

Each Ultra Text build ran on a separate page. The Three Blocks column comes from the candidate page. The two Ultra Text sample ranges overlapped in every row. At 10,000 glyphs the candidate had a lower median on continuous drags and a higher median on jumps. These results depend on the browser's local monospace font.

In an earlier comparison on 8 December using the same timing floor, Ultra Text 1.3.0 took 60.16 µs per drag step for 10,000 fixed-pitch glyphs. The build tested that day took 4.38 µs. The three-blocks control measured 1.76 ms and 1.86 ms in those runs.

On the Windows 11 laptop, the Ryzen 7 250 ran the same CPU sequence in Chrome
158.0.8127.108. The candidate had a higher 10,000-glyph median for dragging and a
lower one for jumps. Each build ran once on its own page, so these small CPU differences
need repeat trials before drawing conclusions.

| Glyphs | Width changes | Ultra Text 1.5.0 (µs/change) | Ultra Text 1.6 candidate (µs/change) | Three Blocks (µs/change) |
| -----: | ------------- | ---------------------------: | -----------------------------------: | -----------------------: |
|  1,000 | Drag          |                         0.93 |                                 0.91 |                      180 |
|  1,000 | Jumps         |                         5.49 |                                 5.44 |                      180 |
| 10,000 | Drag          |                         5.08 |                                 5.55 |                    1,913 |
| 10,000 | Jumps         |                        65.23 |                                50.59 |                    1,954 |

### Dragging through GPU completion

The 1.6 candidate’s full-frame check uses the ecosystem suite’s proportional Noto Sans font, real SDF and MSDF textures, and a 3200 × 2400 render target. A 31 CSS-pixel divider drag generates 64 frames, one pixel at a time and back. Each width change includes layout, submission and GPU completion. Four fresh page pairs alternate renderer order. A readback checks that the widened text visibly changed and that returning to the initial width restored the original frame within two channel levels.

| Visible glyphs | Ultra Text (ms/frame) | Three Blocks (ms/frame) |
| -------------: | --------------------: | ----------------------: |
|          1,000 |                 0.749 |                   1.052 |
|         10,000 |                 0.944 |                   3.307 |

These are medians of the four per-page medians on the M3 Max and Chrome build above. All 16 pages passed the frame checks. In an earlier six-round test on 8 December, the 1,000-glyph paragraph cycled through widths of 480, 720, 540 and 600 CSS pixels. Median time through GPU completion was 0.83 ms for Ultra Text, 0.78 ms for Ultra Text 1.3.0 and 1.38 ms for three-blocks. The final two layouts in each round were checked against fresh renders at those widths.

The Windows laptop rendered the same 16 pages on its Radeon 780M. Every page
passed the initial image, visible motion and return-to-start checks.

| Visible glyphs | Ultra Text (ms/frame) | Three Blocks (ms/frame) |
| -------------: | --------------------: | ----------------------: |
|          1,000 |                 3.075 |                   3.955 |
|         10,000 |                 3.496 |                   6.071 |

To reproduce, prepare a local checkout containing the ecosystem benchmark suite (`benchmarks/vs-ecosystem`) and build this repository with `pnpm build`. Pass the checkout root as an argument (or via `ECOSYSTEM_BENCH_DIR`). The server expects the suite’s dependencies in its own `node_modules` directory or in the directory named by `VS_ECOSYSTEM_DEPS`. Open the printed loopback URL in a WebGPU browser. The page includes every frame time in its JSON output.

```sh
node benchmarks/dynamic-text/serve-drag.js /path/to/checkout
```
