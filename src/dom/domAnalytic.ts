import type { Group, InstancedBufferGeometry } from 'three/webgpu'

import type { buildWindfoilBackend, WindfoilBackend } from '../windfoil/runtime.js'
import type { TracedOutlines } from '../windfoil/tracedOutlines.js'
import type * as TracedOutlinesModule from '../windfoil/tracedOutlines.js'
import type { GlyphTextMaterial } from '../text/GlyphTextMaterial.js'
import type { ReflowState } from '../text/reflow.js'
import type * as ReflowModule from '../text/reflow.js'
import type { ResolvedTextTone } from '../text/tone.js'
import type { DomLayoutSnapshot, GlyphRequest, SdfAtlas, SdfMotionOptions } from '../types.js'
import type * as DomExtrasModule from './domExtras.js'
import type { AnalyticIncrementalPatch, PatchMatchesPrev } from '../windfoil/mixed.js'

export type DomExtrasModuleType = typeof DomExtrasModule

export interface AnalyticRetainedResult {
  readonly retained: WindfoilBackend | null
  readonly traced: TracedOutlines | null
}

export interface AnalyticBuildCallbacks {
  readonly preloadBackend: Promise<typeof buildWindfoilBackend | null> | null
  readonly loadBackend: (kind: 'slug' | 'windfoil') => Promise<typeof buildWindfoilBackend>
  readonly preloadTraced: Promise<typeof TracedOutlinesModule | null> | null
  readonly loadTraced: () => Promise<typeof TracedOutlinesModule>
  readonly buildAtlas: (
    requests: DomLayoutSnapshot['requests'],
    signal: AbortSignal,
    appendable?: boolean | 'headroom',
  ) => Promise<SdfAtlas>
  readonly appendAtlas?: (
    atlas: SdfAtlas,
    requests: readonly GlyphRequest[],
    signal: AbortSignal,
  ) => Promise<SdfAtlas | null>
}

export interface AnalyticContentBundle {
  readonly g: Group
  readonly m: GlyphTextMaterial
  readonly tg: InstancedBufferGeometry
  readonly a: boolean
  sm(change: SdfMotionOptions, live: SdfMotionOptions): void
  st(tone: ResolvedTextTone | null): boolean
  ud(snapshot: DomLayoutSnapshot, backend: WindfoilBackend, motion: SdfMotionOptions): void
  rg(geometry: InstancedBufferGeometry): void
  rf(
    snapshot: DomLayoutSnapshot,
    width: number,
    motion: SdfMotionOptions,
    rm: typeof ReflowModule,
    reflowState: ReflowState | null,
  ): {
    readonly width: number
    readonly height: number
    readonly lines: number
    readonly state: ReflowState
  }
  cs(
    snapshot: DomLayoutSnapshot,
  ): readonly [
    glyphs: number,
    shapes: number,
    colorGlyphs: number,
    fallbackGlyphs: number,
    switchableGlyphs: number,
  ]
  u(
    snapshot: DomLayoutSnapshot,
    backend: WindfoilBackend,
    motion: SdfMotionOptions,
    tone?: ResolvedTextTone | null,
    patch?: AnalyticIncrementalPatch | null,
    patchMatchesPrev?: PatchMatchesPrev | null,
  ): boolean
  d(): void
}
