# Repository guide for coding agents

These instructions apply to the entire repository. Keep changes narrow, preserve unrelated
work in the tree, and use the source and tests as the authority when prose disagrees.

For **using the library in an app**, start with the [bundled Agent Skill](./skills/ultra-text/SKILL.md).
It routes Three.js, React, Vue and raw WebGPU integrations to their examples. The instructions
below cover work on the library itself.

## Toolchain

- Node.js 22.23.2, pinned in `.node-version` and shared by CI
- pnpm 12.31.0, pinned in `package.json`
- TypeScript 7 in strict ESM mode, with the TypeScript 6 API compatibility package for ESLint
- Three.js r188 (`0.188.0` in development) through `three/webgpu` and `three/tsl`. The peer
  range is `>=0.187.0`. Check r187 or another release with
  `THREE_COMPAT_DIR=<its three folder> pnpm compat:three`.
- Vitest with jsdom for unit tests

Install with:

```sh
pnpm install --frozen-lockfile
```

## Source of truth

- `src/index.ts`, `src/vanilla.ts`, `src/slug.ts`, `src/slug-vanilla.ts`, `src/sdf.ts`,
  `src/three-sdf.ts`, and `src/mini.ts` define the supported package boundary
  (`ultra-text`, `ultra-text/vanilla`, `ultra-text/slug`, `ultra-text/slug-vanilla`,
  `ultra-text/sdf`, `ultra-text/three-sdf`, `ultra-text/mini`, and `./package.json`).
  Do not introduce or document deep imports.
- `src/types.ts` defines the public data and option contracts.
- `package.json` defines canonical commands, package contents, peer ranges, and the measured
  size budgets of the public entries and each optional chunk.
- `README.md` documents user-facing behavior. Update it when public behavior changes.
- `CHANGELOG.md` follows Keep a Changelog; add concise entries under `## [Unreleased]` for
  meaningful public changes.

## Repository map

| Path                  | Responsibility                                                                     |
| --------------------- | ---------------------------------------------------------------------------------- |
| `src/dom/`            | DOM capture, layout engines, retained `DomText` lifecycle, observers, disposal.    |
| `src/atlas/`          | Glyph rasterization plus CPU EDT and WebGPU/TSL atlas generation.                  |
| `src/text/`           | Instanced geometry, TSL materials, motion, clipping, shadows, and reflow.          |
| `src/windfoil/`       | Experimental analytic-outline backend, SVG conversion, colour layers and emoji.    |
| `src/slug/`           | Experimental Slug analytic-outline backend sharing Windfoil's outline provider.    |
| `src/vanilla.ts`      | Three.js-free `ultra-text/vanilla` entry: raw WebGPU/CPU atlases and typed packs.  |
| `src/slug.ts`         | `ultra-text/slug` entry: Three.js Slug-only `DomSlug`/`SlugText` with no SDF code. |
| `src/slug-vanilla.ts` | Three.js-free `ultra-text/slug-vanilla` entry: raw WebGPU Slug and WGSL pipeline.  |
| `src/sdf.ts`          | `ultra-text/sdf` entry: draws prebaked captions in a WebGPU pass, no DOM capture.  |
| `src/three-sdf.ts`    | `ultra-text/three-sdf` entry: the SDF parts for Three.js labels sharing an atlas.  |
| `src/mini.ts`         | `ultra-text/mini` draws static HTML (`DomText`) and strings (`Text`) as meshes.    |
| `skills/`             | The Agent Skill shipped in the npm package.                                        |
| `tests/`              | jsdom unit tests for CPU logic, graph wiring, lifecycle, and public behavior.      |
| `.github/`            | CI and tag-driven npm release workflows.                                           |

## Invariants

- Preserve `.js` suffixes in TypeScript relative imports; emitted ESM depends on them.
- Keep public runtime exports and type exports routed through the relevant `index.ts` files.
- The Three.js peer range is open from r187. WebGPU and TSL APIs move between minors: run
  `pnpm compat:three` against each new release and fix what it shows.
- Use `three/webgpu` and `three/tsl`; the classic `WebGLRenderer` is unsupported.
- Keep the expensive DOM read, glyph rasterization, and geometry construction out of the
  steady-state render path.
- Preserve transactional rebuilds: newer work aborts superseded work, and live content is
  swapped only after its replacement is ready.
- Preserve idempotent disposal and release partial resources on failure or abort.
- Keep GPU and CPU atlas modes compatible at the public `SdfAtlas` boundary. `auto` must
  remain able to fall back to CPU generation.
- For live SDF text in Three.js, use `atlasMode: 'auto'` unless a workload needs a specific
  encoder. Cold monochrome atlases can use CPU generation up to 1,048,576 texels with
  padding up to 12 and no mipmaps. Leave GPU prewarming off for this path. Preserve the
  existing CPU EDT on the Windows RTX 5060 Laptop and Radeon 780M, and keep the vanilla
  policy specific to those devices. Rendering still uses WebGPU. Respect explicit CPU/GPU
  choices and existing GPU preparation.
- Choose canvas backing before the first `getContext('2d')`. For immediate CPU pixel reads
  pass the internal `gpuUpload: false` and reuse measured pixels where possible. Keep direct
  uploads on the GPU path. Check the initialized renderer backend since `navigator.gpu`
  can exist after a WebGL2 fallback.
- When changing atlas selection, time `auto`, forced CPU, and prewarmed GPU in interleaved
  first-frame trials. Record the encoder actually used and check the selection in ordinary
  Chrome, which can expose only the GPU architecture.
- Keep `FIRST_FRAME_MODULES` in `vite.config.ts` (and `tests/first-frame-compile-hints.test.ts`)
  in sync with modules imported on a cold `DomSdf.create()` / `DomSlug.create()` so V8's
  `//# allFunctionsCalledOnLoad` compile hint covers the cold first-frame path.
- Treat `DomText.options` as frozen caller input, not a resolved-default object.
- Internal off-screen capture hosts (`src/dom/textHost.ts`, `src/dom/TextBatch.ts`,
  `src/atlas/vanillaCore.ts`) must keep
  `-webkit-text-size-adjust: none; -moz-text-size-adjust: none; text-size-adjust: none;` so
  mobile browsers never inflate string-API captures. Never mutate CSS on caller-owned
  `DomText` / `DomSlug` elements; keep mobile `text-size-adjust: none`, integer pixel
  `line-height` (avoiding iOS WebKit fractional quantization such as `19.5px → 19.0px`), and
  measured capture-height normalization guidance in the agent skill and docs.
- Keep the package side-effect-free and tree-shakeable.
- Add or update tests with behavior changes. Prefer regression tests that fail before the
  fix.

## Change workflow

1. Inspect `git status` and the focused diff before editing. Existing changes belong to the
   user unless the task says otherwise.
2. Read the nearest source, tests, and public types before changing behavior.
3. Make the smallest coherent change and keep the public root export explicit.
4. Run targeted tests while iterating.
5. Run the verification appropriate to the change's scope below before handoff.

Useful targeted commands:

```sh
pnpm exec vitest run tests/dom-sdf.test.ts
pnpm exec vitest run tests/build-atlas.test.ts
pnpm exec prettier --check README.md AGENTS.md
pnpm build && pnpm check:examples
```

| Change                            | Minimum verification                                         |
| --------------------------------- | ------------------------------------------------------------ |
| Markdown only                     | Prettier check for the changed Markdown files.               |
| DOM, atlas, text, or public types | Relevant Vitest file, then `pnpm test` and `pnpm typecheck`. |
| Package metadata or exports       | `pnpm package:check`.                                        |
| Broad or release-facing           | `pnpm check`, then a rendering check in a WebGPU browser.    |

`pnpm check` runs formatting, lint, type-checking, coverage, the library build, size limits,
`publint`, `attw`, and a pack dry run. CI runs the same command. The unit suite does not
render; prefer local WebGPU hardware for rendering checks.

CI has two more jobs that `pnpm check` does not run. One loads the built entries on each
supported Three.js version (`THREE_COMPAT_DIR=/path/to/three pnpm run compat:three`). The Render
parity workflow compares pictures with the published 1.5.0 package on Three.js r187, on
SwiftShader (`pnpm check:render --software --baseline … --baseline-three …`). Run both before a
release.

After building, `pnpm check:examples` compiles the README quick start and the skill's
`ts` examples against the public package declarations. It runs as part of `pnpm package:check`.
Check framework snippets in a consumer with the matching React or Vue starter.

Shader snapshot tests (`tests/sdf-shaders.test.ts`, `tests/windfoil-shaders.test.ts`) pin the
WGSL that the development Three.js generates. When only Three.js changes, diff the old and new
shaders, confirm the difference is code generation alone, then re-record the pins.

## Saving and resuming long work

Sessions, subagents and workflows can be interrupted at any time. Work so that an
interruption loses minutes, not hours.

- Keep a progress log for multi-step tasks in the git-ignored `reports/<task>/`: what is done,
  what is left, test results and decisions. Update it after every edit batch and test run.
- Snapshot the working tree to local `wip/<task>/<stamp>` branches through a throwaway index
  (`GIT_INDEX_FILE`), so HEAD, the shared index and the files stay untouched. Never stash,
  commit, reset or push just to save.
- A restarted agent first reads its log and the files it owns, then continues from there.

## Generated and local files

Never hand-edit or commit generated output and local caches: `dist/`, `coverage/`,
`reports/`. The package build recreates `dist/`.

Keep performance claims reproducible and hardware-qualified. Prefer same-session A/B
measurements over unqualified frame-rate numbers.

## Releases

Do not publish locally. The release workflow publishes an exact `v*` tag to npm with
provenance and requires the tag to match `package.json`. Keep release changes intentional:
version, changelog, tests, package checks, then tag.
