<!-- SPDX-License-Identifier: MIT -->

# Framework Integration Reference (R3F, TresJS)

Starter components are **copy-once consumer source files** licensed under **MIT**—not npm subpaths (`ultra-text/r3f` and `ultra-text/tres` do not exist). Always import runtime code from `ultra-text`, `ultra-text/slug`, `ultra-text/vanilla`, or `ultra-text/slug-vanilla`.

## Starter files (download or copy from the docs site)

| Framework                     | Starter file(s)                                                                       | Library entry | Notes                                                                              |
| ----------------------------- | ------------------------------------------------------------------------------------- | ------------- | ---------------------------------------------------------------------------------- |
| React Three Fiber v9 (stable) | `https://ultra-text.makio.io/integrations/r3f/UltraText.tsx`                          | `ultra-text`  | Uses `gl={async ({ canvas }) => ...}` and `useThree((s) => s.gl)`.                 |
| React Three Fiber v10 (alpha) | `https://ultra-text.makio.io/integrations/r3f/v10/UltraText.tsx`                      | `ultra-text`  | Uses `renderer={async ({ canvas }) => ...}` and `useThree((s) => s.renderer)`.     |
| TresJS / Vue 3                | `https://ultra-text.makio.io/integrations/tres/UltraText.vue` & `UltraTextCanvas.vue` | `ultra-text`  | Add `vue({ ...templateCompilerOptions })` from `@tresjs/core` in `vite.config.ts`. |

Canonical integration guide for coding agents: `https://ultra-text.makio.io/integrations/AGENTS.md`

## Declarative & HTML-capture usage

All copy-once starters support **both** declarative string text (`Text`) and live DOM capture (`DomText`):

- **R3F (`UltraText.tsx` / `v10/UltraText.tsx`)**:
  ```tsx
  <UltraTextCanvas>
    <UltraText css={{ fontSize: 48, color: '#ffffff', width: 400, textAlign: 'center' }}>
      Hello WebGPU
    </UltraText>
    <UltraText source={sourceEl} />
  </UltraTextCanvas>
  ```
- **TresJS (`UltraText.vue` / `UltraTextCanvas.vue`)**:
  ```vue
  <UltraTextCanvas>
    <UltraText text="Hello WebGPU" :css="{ fontSize: 48, color: '#ffffff' }" />
    <UltraText :source="sourceEl" />
  </UltraTextCanvas>
  ```

## Migrating from `troika-three-text` / `@react-three/drei <Text>`

With the starters' default `pixelsPerUnit: 100`, `1` world unit = `100` CSS px. Outline and shadow lengths are local units
too (`width: 0.02` = 2 CSS px), never CSS px; `padding` is in atlas texels and caps how wide they can grow:

| `troika` / `drei <Text>`            | `ultra-text` equivalent                                                                                                         |
| ----------------------------------- | ------------------------------------------------------------------------------------------------------------------------------- |
| `fontSize={0.48}`                   | `css={{ fontSize: 48 }}`                                                                                                        |
| `color="#ff5500"`                   | `css={{ color: '#ff5500' }}`                                                                                                    |
| `maxWidth={4}`                      | `css={{ width: 400 }}` (add `options={{ reflowable: true }}` for `reflow()`)                                                    |
| `textAlign="center"`                | `css={{ textAlign: 'center' }}`                                                                                                 |
| `outlineWidth={0.02}`               | `options={{ outline: { width: 0.02 }, padding: 24 }}`                                                                           |
| `outlineColor="#000"`               | `options={{ outline: { color: '#000', opacity: 1 } }}`                                                                          |
| `outlineBlur`                       | `options={{ outline: { width: 0.02, blur: 0.01, color: '#000' }, padding: 24 }}`                                                |
| `anchorX="center" anchorY="middle"` | `center={true}` (default on starters via `anchor: 'center'`), or `options={{ anchor: 'center' }}` / `anchor: [ax, ay]` directly |
| `onSync={fn}`                       | `await text.ready` / `await DomText.create(...)` / `await text.rebuild()`                                                       |

## Lifecycle & correctness rules for frameworks

1. **Keep source HTML outside the canvas**: render normal semantic HTML (`<article ref={setSource}>`) in the DOM, mark blocks with `data-text-block` (or `data-sdf-block`)—or omit `textSelector` on simple HTML so `root` captures as one implicit block while still honoring `data-text-ignore` and `data-text-rect`—and never apply `hidden` or `display: none`.
2. **Await initialization + fonts inside the async effect**:
   - Wait for `await renderer.init()` (or `Promise.all([gpuRenderer.init(), document.fonts.ready])` in TresJS) before calling `DomText.create`.
   - Always pass `{ signal: controller.signal }`, check `if (controller.signal.aborted)` before and after every `await`, and call `next.dispose()` immediately if aborted before state assignment (critical for React Strict Mode double-mounting and fast prop swaps).
3. **Clean up on unmount or source change**:
   - Abort the in-flight `AbortController`.
   - Detach (`owned?.removeFromParent()`) and dispose (`owned?.dispose()`) the `DomText` instance.
   - Keep `renderer.dispose()` owned by the canvas wrapper—never dispose the shared renderer from a text component.
4. **Keep `options` reference-stable**: declare `const textOptions = { quality: 'high' } as const` outside the component or wrap in `useMemo`, because a new `options` object identity triggers a full teardown and rebuild.
5. **Account for `pixelsPerUnit: 100` in 3D scenes**: the framework starters default to `100` CSS pixels per world unit so a 600 px card is `6` units wide. Scale Z depths and motion strength accordingly:
   ```ts
   const pixelsPerUnit = options?.pixelsPerUnit ?? 100
   // e.g. panelDepth: -1 / pixelsPerUnit, motion: { mode: 'slide-up', strength: 18 / pixelsPerUnit }
   ```
6. **On-demand & continuous render loops (`frameloop="demand"`)**: library `motion.mode` defaults to `'none'` (`1.4.0`), and the R3F and TresJS starters wire `anchor` (`'center'` when `center={true}`) plus `onChange -> invalidate()`, eliminating any per-frame `useFrame`/`useLoop` centering loop. `<UltraTextCanvas frameloop="demand">` in R3F works out of the box (and `UltraText` also invalidates on cleanup/DOM rebuilds). Keep `frameloop="always"` / `render-mode="always"` only when using animated TSL `motion` or scene-driven animation.
7. **SSR frameworks (Next.js, Nuxt, SvelteKit, Astro)**: DOM measurement and WebGPU require a browser. Guard capture and mount `<UltraTextCanvas>` only on the client.

## Verified baselines

- **Three.js**: `>=0.187.0 <0.188.0` (matches `package.json` peer dependency; use one Three.js copy).
- **R3F v9**: `@react-three/fiber` 9.8.2 + React 19.3.1 (verified 24 November 2026 with Three.js `0.187.0`).
- **R3F v10 alpha**: `@react-three/fiber` 10.0.0-alpha.6 + React 19.3.1 (prerelease APIs subject to change).
- **TresJS**: `@tresjs/core` 5.12.0 + Vue 3.5.47 (verified 4 December 2026 with Three.js `0.187.0`).
