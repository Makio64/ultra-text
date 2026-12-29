<!-- SPDX-License-Identifier: MIT -->

# React Three Fiber and TresJS

Choose the starter that matches the app's installed framework. Copy the files into the app
beside the example component and keep the [MIT notice](https://ultra-text.makio.io/integrations/LICENSE).
They import `ultra-text` and use one shared Three.js installation (r187 or later). There are no
`ultra-text/r3f` or `ultra-text/tres` package exports.

| Framework         | Files                                                                                                                                                                     | Renderer setup                                                                                              |
| ----------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------- |
| R3F 9             | [UltraText.tsx](https://ultra-text.makio.io/integrations/r3f/UltraText.tsx)                                                                                               | `gl` factory and `state.gl`                                                                                 |
| R3F 10 prerelease | [UltraText.tsx](https://ultra-text.makio.io/integrations/r3f/v10/UltraText.tsx)                                                                                           | `renderer` factory and `state.renderer`                                                                     |
| TresJS 5 / Vue 3  | [UltraText.vue](https://ultra-text.makio.io/integrations/tres/UltraText.vue) and [UltraTextCanvas.vue](https://ultra-text.makio.io/integrations/tres/UltraTextCanvas.vue) | In Vite import `templateCompilerOptions` from `@tresjs/core` and use `vue({ ...templateCompilerOptions })`. |

The starters create a WebGPU canvas. If a scene already has an initialized `WebGPURenderer`,
put just `UltraText` inside that scene. Mount the canvas on the client in SSR apps.
Keep the HTML source outside the canvas. Give its parent and the canvas room to lay out.

For Chinese, Japanese or Thai, put the [language-tagged HTML](./three-tsl.md#multilingual-html)
in the source element. Keep `lang` on each line when rendering translated strings.

## React Three Fiber

Use a callback ref with state so React passes the element on mount and on replacement.
Reading `ref.current` during the initial render alone won't trigger that update.

```tsx
import { useState } from 'react'
import { UltraText, UltraTextCanvas } from './UltraText'

const options = { quality: 'high' } as const

export function Heading({ title }: { title: string }) {
  const [source, setSource] = useState<HTMLHeadingElement | null>(null)
  return (
    <div style={{ height: 320, background: '#101820' }}>
      <h1 ref={setSource} style={{ position: 'absolute', clipPath: 'inset(100%)', color: 'white' }}>
        {title}
      </h1>
      <UltraTextCanvas frameloop="demand">
        <UltraText source={source} options={options} />
      </UltraTextCanvas>
    </div>
  )
}
```

For a string alone, omit the heading and ref and use
`<UltraText css={{ fontSize: 32, color: 'white' }}>{title}</UltraText>`.

## TresJS

```vue
<script setup lang="ts">
import { ref } from 'vue'
import UltraText from './UltraText.vue'
import UltraTextCanvas from './UltraTextCanvas.vue'

defineProps<{ title: string }>()
const source = ref<HTMLHeadingElement | null>(null)
</script>

<template>
  <div style="height: 320px; background: #101820">
    <h1 ref="source" style="position: absolute; clip-path: inset(100%); color: white">
      {{ title }}
    </h1>
    <UltraTextCanvas>
      <UltraText :source="source" />
    </UltraTextCanvas>
  </div>
</template>
```

For a string alone, omit the heading and ref and use
`<UltraText :text="title" :css="{ fontSize: 32, color: 'white' }" />`.

## Editing or adapting the starters

- Change the HTML, `text`, `css` or `cssClass` for live edits. Keep the `options` object stable
  across renders. Replacing it or the source element recreates the capture.
- The starters center the capture and use 100 CSS pixels per local unit. When migrating from
  Drei or Troika, a font size of 0.48 and max width of 4 become `css={{ fontSize: 48, width: 400 }}`.
  Set the color and alignment in CSS and load fonts with `@font-face`. For a two-pixel outline
  use `{ outline: { width: 0.02, color: '#000' }, padding: 24 }` in the stable options object.
  Outline and shadow lengths use local units, padding uses atlas texels.
- For sync notifications pass `options.onChange`. Preserve the starter's `invalidate()` call on
  capture, rebuild, reflow and removal. Use continuous rendering for motion or time-based TSL.
- In custom wrappers, await renderer initialization and fonts. Pass an `AbortSignal` to
  creation, abort on cleanup, and dispose any result that arrives after cleanup. Detach
  and dispose owned text on replacement or unmount. The canvas owns the renderer.
- Type-check the copied files with the app. Exercise text edits, element swaps and unmounts
  in a browser, including React Strict Mode. See the [integration guide](https://ultra-text.makio.io/integrations/AGENTS.md)
  for the tested framework versions.
