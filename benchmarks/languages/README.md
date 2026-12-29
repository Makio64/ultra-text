# Chinese, Japanese and Thai on WebGPU

[Copy the HTML, CSS and TypeScript](../../README.md#language-support) ·
[Try the demo](https://ultra-text.makio.io/demo?sample=languages&textBackend=sdf)

These WebGPU captures show the same four lines at 26 CSS pixels, with a 48 px line height
and a 2× drawing buffer. Each device uses its own system fonts. Notice the different forms
of 园 and 園, the kana in the third line, and the vowel and tone mark above น in นี้.

| Safari on iPhone 12 Pro Max                                                           | Chrome on Windows 11, Radeon 780M                         |
| ------------------------------------------------------------------------------------- | --------------------------------------------------------- |
| ![Simplified Chinese, Traditional Chinese, Japanese and Thai on iPhone](./iphone.png) | ![The same text with Windows system fonts](./windows.png) |

## What we checked

On 27 December 2026 we ran Three.js r188 with the SDF renderer, Range layout and both
`textShaping: 'auto'` and `'browser'`. Each test rendered four language-tagged blocks,
edited all four sentences, then reduced the container from 400 to 230 CSS pixels.

| Device                  | Browser                | Initial, edited and wrapped text vs r188 baseline | Second text object vs the same object rendered alone |
| ----------------------- | ---------------------- | ------------------------------------------------- | ---------------------------------------------------- |
| iPhone 12 Pro Max       | Safari, iOS 26.7.1     | 12/12                                             | 8/8                                                  |
| Radeon 780M             | Chrome 159, Windows 11 | 12/12                                             | 8/8                                                  |
| GeForce RTX 5060 Laptop | Chrome 159, Windows 11 | 12/12                                             | 8/8                                                  |
| Apple M3 Max            | Chrome 159, macOS      | 12/12                                             | 8/8                                                  |

Counts include both initialization orders. A match means every RGBA byte agreed on that device.
The baseline was [7c371c2](https://github.com/Makio64/ultra-text/commit/7c371c24fb2dd6103bcc0ea5e43fd09c48be7a5f).
A live edit can retain older glyphs in a differently packed atlas. We compared each new
object with a fresh isolated capture using the same packing. We also inspected the
renders for missing glyphs, clipped marks and broken punctuation.

## Small type

These are WebGPU readbacks from Safari on the same iPhone 12 Pro Max, with Three.js
r188 and `quality: 'high'`. The drawing buffer uses one pixel per CSS pixel to make
small strokes easier to compare. Open either image at its original size. Each group
uses 36, 23, 16 or 12 px text, in descending order.

| Previous high-quality SDF                                                                              | Four samples with one shared mip level                                        |
| ------------------------------------------------------------------------------------------------------ | ----------------------------------------------------------------------------- |
| ![Earlier iPhone render of Chinese, Japanese, Thai and Latin at four sizes](./iphone-small-before.png) | ![Updated iPhone render of the same text and sizes](./iphone-small-after.png) |

Look at the gaps in **憂鬱** and the marks above **น้ำ**. The new filter avoids
blurring the four samples a second time. Standard SDF still uses one sample.

For moving text, check the same line at several distances and angles. Each renderer
handles the small details differently.

| Renderer                   | Detail to check                                                                                                                                                               |
| -------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| SDF with `quality: 'high'` | Look at the thin strokes of **鬱** as the line tilts away. Outlines and drop shadows use explicit gradients to keep the edges steady.                                         |
| Slug                       | Watch the rounded corners of **園** as the line moves by fractions of a pixel. Slug blends its horizontal and vertical coverage estimates when the rays have similar weights. |
| Windfoil                   | Inspect the center of the full stop **。**. At three pixels across, Windfoil now integrates the outline to keep the opening visible.                                          |

We checked 11 SDF scenes with plain text, outlines and drop shadows. For each scene,
we drew two independent copies and repeated each draw three times. All 396 redraws
matched their initial frames. The six configurations were Safari on iPhone at 1× and
2×, Chrome on both Windows GPUs, and Chrome on the Mac with WebGPU and WebGL2.

## Regional glyph forms

A character like **骨** can have different forms in different languages. To see
what the current browser and font support, put the same text under each language tag.

```html
<section style="font: 48px/96px sans-serif">
  <div data-text-block lang="zh-Hans">骨直花糸清，。</div>
  <div data-text-block lang="zh-Hant">骨直花糸清，。</div>
  <div data-text-block lang="ja">骨直花糸清，。</div>
  <div data-text-block lang="th">เช้านี้ดอกไม้</div>
</section>
```

We compared the 21 CJK masks with independent Canvas 2D draws on all four devices
above, then repeated the test with the Thai line present. All 21 matched in both runs.
Chrome showed regional differences. Safari chose the same forms for this generic
font, so use explicit language-specific fonts if the distinction matters.

For labels that change between a digit and a Han character, set the language on the
batch parent and reserve both characters with `extraGlyphs: '7骨'`. The reserved
character uses the same key as the next edit, so switching scripts can reuse the atlas.

We rendered the lines together and separately with both SDF quality settings,
Slug and Windfoil, then changed just the language tags and rebuilt. For each CJK
row we summed the absolute differences in ink coverage, using the green channel’s
distance from white. The largest difference was 0.16% of the isolated row’s total
ink. Atlas packing can change subpixel rounding.

## Run the regression check

Run `pnpm build` and `pnpm check:render` in the repository with WebGPU Chrome installed.
The [render fixture](../../scripts/render-fixtures.js) renders these strings in isolation
and with a second atlas in the same renderer. It checks both shaping modes and redraws
the first object to verify its glyphs stayed intact. It also compares three redraws of
high-quality SDF with an outline and drop shadow to catch flicker. The same fixture
runs on a connected browser through `pnpm check:device`. Use the demo to inspect the
actual font coverage on your devices. Identical images alone cannot detect a font
missing on both sides.
