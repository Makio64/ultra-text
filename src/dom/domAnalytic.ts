import {
  WebGPUBackend,
  type Group,
  type InstancedBufferGeometry,
  type WebGPURenderer,
} from 'three/webgpu'

import type * as MixedModule from '../windfoil/mixed.js'
import type { WindfoilBackend, WindfoilBuildOptions } from '../windfoil/runtime.js'
import type { TracedOutlines } from '../windfoil/tracedOutlines.js'
import type * as SlugRuntime from '../slug/runtime.js'
import type * as WindfoilRuntime from '../windfoil/runtime.js'
import type * as TracedOutlinesModule from '../windfoil/tracedOutlines.js'
import type { GlyphTextMaterial } from '../text/GlyphTextMaterial.js'
import type { ReflowState } from '../text/reflow.js'
import type * as ReflowModule from '../text/reflow.js'
import type { ResolvedTextTone } from '../text/tone.js'
import type {
  DomLayoutSnapshot,
  DomSdfOptions,
  GlyphRequest,
  SdfAtlas,
  SdfMotionOptions,
  WindfoilOptions,
} from '../types.js'
import type * as DomExtrasModule from './domExtras.js'
export type DomExtrasModuleType = typeof DomExtrasModule
import type { AnalyticIncrementalPatch, PatchMatchesPrev } from '../windfoil/mixed.js'

export type { AnalyticIncrementalPatch, PatchMatchesPrev } from '../windfoil/mixed.js'

export function resolveAnalyticPlan(
  renderer: WebGPURenderer,
  opts: DomSdfOptions,
  mayAuto: boolean,
  req: 'sdf' | 'windfoil' | 'slug' | 'auto',
): { readonly backendKind: 'sdf' | 'windfoil' | 'slug'; readonly analytic: WindfoilOptions } {
  interface CapBackend {
    readonly isWebGPUBackend?: boolean
    readonly device?: {
      readonly limits?: {
        readonly maxVertexBuffers?: number
        readonly maxStorageBuffersPerShaderStage?: number
        readonly maxStorageBuffersInFragmentStage?: number
      }
    }
  }
  const b = renderer.backend as CapBackend | undefined
  const limits = b?.device?.limits
  const slugOk =
    !!b &&
    (b.isWebGPUBackend === true || b instanceof WebGPUBackend) &&
    (limits?.maxVertexBuffers ?? 8) >= 8 &&
    (limits?.maxStorageBuffersInFragmentStage ?? 8) >= 2 &&
    (limits?.maxStorageBuffersPerShaderStage ?? 8) >= 2
  const backendKind: 'sdf' | 'windfoil' | 'slug' = mayAuto
    ? slugOk
      ? 'slug'
      : 'sdf'
    : (req as 'sdf' | 'windfoil' | 'slug')
  const analytic: WindfoilOptions =
    mayAuto && backendKind === 'slug'
      ? {
          ...opts.windfoil,
          ...opts.slug,
          sdfBelowPx: opts.slug?.sdfBelowPx ?? opts.windfoil?.sdfBelowPx ?? opts.bakeSize ?? 96,
          fallback: 'sdf-glyphs',
        }
      : ((backendKind === 'slug' ? (opts.slug ?? opts.windfoil) : opts.windfoil) ?? {})
  return { backendKind, analytic }
}

export interface AnalyticRetainedResult {
  readonly retained: WindfoilBackend | null
  readonly traced: TracedOutlines | null
}

export interface AnalyticBuildCallbacks {
  readonly preloadBackend: Promise<typeof SlugRuntime | typeof WindfoilRuntime | null> | null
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

export async function buildDomAnalyticBackend(
  renderer: WebGPURenderer,
  doc: Document,
  snapshot: DomLayoutSnapshot,
  opts: DomSdfOptions,
  backendKind: 'windfoil' | 'slug',
  analytic: WindfoilOptions,
  headroom: boolean,
  existingTraced: TracedOutlines | null,
  resetAtlas: boolean,
  signal: AbortSignal,
  throwIfAborted: (s: AbortSignal) => void,
  callbacks: AnalyticBuildCallbacks,
): Promise<AnalyticRetainedResult> {
  if (analytic.outlineProvider !== undefined && typeof analytic.outlineProvider !== 'function') {
    throw new TypeError(
      `DomSdf: textBackend "${backendKind}" requires ${backendKind}.outlineProvider`,
    )
  }
  let traced = existingTraced
  const createdTraced = !traced && !analytic.outlineProvider
  let resolved: WindfoilBuildOptions
  if (analytic.outlineProvider) {
    resolved = { ...analytic, outlineProvider: analytic.outlineProvider }
  } else {
    if (!traced) {
      const { createTracedOutlineProvider } =
        (await callbacks.preloadTraced) ?? (await callbacks.loadTraced())
      throwIfAborted(signal)
      traced ??= createTracedOutlineProvider(
        doc,
        opts.colorGlyphs === undefined ? {} : { colorGlyphs: opts.colorGlyphs },
      )
    } else if (resetAtlas) traced.clear()
    resolved = {
      ...analytic,
      fallback: analytic.fallback ?? 'sdf-glyphs',
      outlineProvider: traced.provider,
    }
  }
  try {
    const build =
      backendKind === 'slug'
        ? (
            ((await callbacks.preloadBackend) as typeof SlugRuntime | null) ??
            (await import('../slug/runtime.js'))
          ).buildSlugBackend
        : (
            ((await callbacks.preloadBackend) as typeof WindfoilRuntime | null) ??
            (await import('../windfoil/runtime.js'))
          ).buildWindfoilBackend
    return {
      retained: await build(renderer, snapshot.requests, resolved, signal, {
        build: callbacks.buildAtlas,
        ...(callbacks.appendAtlas ? { append: callbacks.appendAtlas } : {}),
        effects: opts,
        headroom,
      }),
      traced,
    }
  } catch (error) {
    if (createdTraced) traced?.dispose?.()
    throw error
  }
}

export function loadMixedExtras(): Promise<{
  createExtraTextParts: typeof MixedModule.createExtraTextParts
}> {
  return import('../windfoil/mixed.js')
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

export async function applyAnalyticContent(
  snapshot: DomLayoutSnapshot,
  backend: WindfoilBackend,
  options: DomSdfOptions,
  motion: SdfMotionOptions,
  tone: ResolvedTextTone | null,
  currentContent: AnalyticContentBundle | null,
  canUpdateInPlace: boolean,
  extrasMod: typeof DomExtrasModule | null,
  signal: AbortSignal,
  throwIfAborted: (s: AbortSignal) => void,
  patch?: AnalyticIncrementalPatch | null,
  patchMatchesPrev?: PatchMatchesPrev | null,
): Promise<AnalyticContentBundle | null> {
  const wantGlyphEm = !!tone?.dilationPx
  const prevGlyphEm = currentContent ? !!currentContent.m.tone?.dilates : null
  if (canUpdateInPlace && currentContent) {
    backend.setGlyphEm(wantGlyphEm)
    let updated: boolean
    try {
      updated = currentContent.u(snapshot, backend, motion, tone, patch, patchMatchesPrev)
    } catch (error) {
      backend.setGlyphEm(prevGlyphEm!)
      throw error
    }
    if (updated) return null
    backend.setGlyphEm(prevGlyphEm!)
  }
  const extra = await import('../windfoil/mixed.js')
  throwIfAborted(signal)
  return extra.createAnalyticContentBundle(
    snapshot,
    backend,
    options,
    motion,
    tone,
    extrasMod,
    prevGlyphEm,
  )
}
