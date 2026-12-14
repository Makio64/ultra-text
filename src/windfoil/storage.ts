import {
  StorageBufferAttribute,
  type BufferAttribute,
  type StorageBufferNode,
  type WebGPURenderer,
} from 'three/webgpu'
import { storage } from 'three/tsl'
import type {
  DomSdfOptions,
  GlyphRequest,
  SdfDropShadowOptions,
  SdfOutlineOptions,
  WindfoilOptions,
  WindfoilOutlineProvider,
} from '../types.js'
import { abortable, throwIfAborted } from './abortable.js'
import { storeOutline, type ResolvedOutline } from './resolveOutline.js'
import type * as WindfoilRequests from './requests.js'
import type { WindfoilStorage } from './WindfoilMaterial.js'

export { abortable, throwIfAborted }

export interface WindfoilStorageHeadroom {
  readonly minCurveFloats?: number
  readonly minRowUints?: number
  readonly rowAlign?: number
  readonly maxCurveFloats?: number
}

export interface RetainedWindfoilStorage extends WindfoilStorage {
  readonly storageBytes: number
  readonly curveCapacityFloats: number
  readonly rowCapacityUints: number
  writeCurves(offsetFloats: number, source: Float32Array): void
  writeRows(offsetUints: number, source: Uint32Array): void
  grow?(
    needCurves: number,
    needRows: number,
    usedCurves: number,
    usedRows: number,
    headroom: WindfoilStorageHeadroom,
  ): boolean
  dispose(): void
}

/** Storage buffers retained by one vec4-packed Slug outline atlas. */
export interface SlugStorage {
  readonly curves: StorageBufferNode<'vec4'>
  readonly rows: StorageBufferNode<'uint'>
}

export interface RetainedSlugStorage extends SlugStorage {
  readonly storageBytes: number
  readonly curveCapacityFloats: number
  readonly rowCapacityUints: number
  writeCurves(offsetFloats: number, source: Float32Array): void
  writeRows(offsetUints: number, source: Uint32Array): void
  grow?(
    needCurves: number,
    needRows: number,
    usedCurves: number,
    usedRows: number,
    headroom: WindfoilStorageHeadroom,
  ): boolean
  dispose(): void
}

/** The text effects of `DomSdfOptions` that an SDF underlay draws for analytic text. */
export type TextEffects = Pick<DomSdfOptions, 'outline' | 'dropShadow'>
/**
 * The effects that draw anything, or null: an outline unless both its width and blur are zero
 * or its opacity at most zero, a drop shadow unless its opacity is at most zero. Values the SDF
 * material rejects, such as a negative width or a NaN, stay for it to reject.
 */
export function drawnEffects({
  outline,
  dropShadow,
}: TextEffects): { outline?: SdfOutlineOptions; dropShadow?: SdfDropShadowOptions } | null {
  const drawn: { outline?: SdfOutlineOptions; dropShadow?: SdfDropShadowOptions } = {}
  if (
    typeof outline === 'object' &&
    (outline.width !== 0 || (outline.blur ?? 0) > 0) &&
    !((outline.opacity ?? 1) <= 0)
  ) {
    drawn.outline = outline
  }
  if (typeof dropShadow === 'object' && !((dropShadow.opacity ?? 0.5) <= 0)) {
    drawn.dropShadow = dropShadow
  }
  return (drawn.outline ?? drawn.dropShadow) ? drawn : null
}
export function disposeWindfoilStorage(renderer: WebGPURenderer, attribute: BufferAttribute): void {
  attribute.dispose()
  const backend = renderer.backend as unknown as {
    has(object: object): boolean
    destroyAttribute(attribute: BufferAttribute): void
  }
  if (backend.has(attribute)) {
    backend.destroyAttribute(attribute)
    renderer.info.destroyAttribute(attribute)
  }
}
function backendHas(renderer: WebGPURenderer, attribute: BufferAttribute): boolean {
  return (
    (renderer.backend as unknown as { has?(object: object): boolean }).has?.(attribute) === true
  )
}

const alignUp = (value: number, align: number): number => Math.ceil(value / align) * align

function headroomCapacity(
  used: number,
  minExtra: number,
  align: number,
  maxAllowed: number,
  minNonEmpty: number,
): number {
  const alignedMax = Math.max(align, Math.floor(maxAllowed / align) * align)
  if (used >= alignedMax) return Math.max(used, minNonEmpty)
  const target = alignUp(Math.max(Math.ceil(used * 1.5), used + minExtra, minNonEmpty), align)
  return Math.max(used, minNonEmpty, Math.min(target, alignedMax))
}

function allocHeadroom<T extends Float32Array | Uint32Array>(
  Ctor: new (n: number) => T,
  src: T,
  cap: number,
): T {
  if (cap === src.length && src.length > 0) return src
  const out = new Ctor(cap)
  if (src.length > 0) out.set(src)
  return out
}

function createRetainedCurveStorage<T extends 'vec2' | 'vec4'>(
  renderer: WebGPURenderer,
  data: { curves: Float32Array; rows: Uint32Array },
  curveType: T,
  curveComponents: 2 | 4,
  headroom?: WindfoilStorageHeadroom | false,
): {
  readonly storageBytes: number
  readonly curveCapacityFloats: number
  readonly rowCapacityUints: number
  readonly curves: StorageBufferNode<T>
  readonly rows: StorageBufferNode<'uint'>
  writeCurves(offsetFloats: number, source: Float32Array): void
  writeRows(offsetUints: number, source: Uint32Array): void
  grow(
    needCurves: number,
    needRows: number,
    usedCurves: number,
    usedRows: number,
    headroom: WindfoilStorageHeadroom,
  ): boolean
  dispose(): void
} {
  const attributes: StorageBufferAttribute[] = []
  let disposed = false
  const dispose = (): void => {
    if (disposed) return
    disposed = true
    for (const attribute of attributes) disposeWindfoilStorage(renderer, attribute)
  }
  const cap = (hr: WindfoilStorageHeadroom) => {
    const limits = (
      renderer.backend as unknown as {
        device?: { limits?: { maxStorageBufferBindingSize?: number; maxBufferSize?: number } }
      }
    ).device?.limits
    const maxBytes = Math.min(
      limits?.maxStorageBufferBindingSize ?? 128 * 1024 * 1024,
      limits?.maxBufferSize ?? 256 * 1024 * 1024,
    )
    const rowAlign = hr.rowAlign ?? 1
    return [
      Math.min(
        Math.floor(maxBytes / (curveComponents * 4)) * curveComponents,
        hr.maxCurveFloats ?? Infinity,
      ),
      Math.floor(maxBytes / (4 * rowAlign)) * rowAlign,
      rowAlign,
    ] as const
  }
  const allocC = (src: Float32Array, need: number, hr: WindfoilStorageHeadroom, maxC: number) =>
    allocHeadroom(
      Float32Array,
      src,
      headroomCapacity(need, hr.minCurveFloats ?? 4096, curveComponents, maxC, curveComponents),
    )
  const allocR = (
    src: Uint32Array,
    need: number,
    hr: WindfoilStorageHeadroom,
    maxR: number,
    align: number,
  ) =>
    allocHeadroom(Uint32Array, src, headroomCapacity(need, hr.minRowUints ?? 512, align, maxR, 1))
  try {
    const cLen = data.curves.length
    let curvesData: Float32Array
    let rowsData: Uint32Array
    if (headroom) {
      const [maxC, maxR, rowAlign] = cap(headroom)
      curvesData = allocC(data.curves, cLen, headroom, maxC)
      rowsData = allocR(data.rows, data.rows.length, headroom, maxR, rowAlign)
    } else {
      curvesData =
        cLen === 0
          ? new Float32Array(curveComponents)
          : cLen % curveComponents !== 0
            ? allocHeadroom(Float32Array, data.curves, alignUp(cLen, curveComponents))
            : data.curves
      rowsData = data.rows.length ? data.rows : new Uint32Array(1)
    }
    attributes.push(
      new StorageBufferAttribute(curvesData, curveComponents),
      new StorageBufferAttribute(rowsData, 1),
    )
    const curves = storage(attributes[0]!, curveType, attributes[0]!.count)
      .toReadOnly()
      .setName('ultraWindfoilCurves')
    const rows = storage(attributes[1]!, 'uint', attributes[1]!.count)
      .toReadOnly()
      .setName('ultraWindfoilRows')
    const bufs: [Float32Array, Uint32Array] = [curvesData, rowsData]
    const write = <A extends Float32Array | Uint32Array>(
      dst: A,
      attr: StorageBufferAttribute,
      off: number,
      src: A,
    ): void => {
      if (src.length === 0) return
      dst.set(src, off)
      if (backendHas(renderer, attr)) {
        attr.addUpdateRange(off, src.length)
        attr.needsUpdate = true
      }
    }
    const growAxis = (
      i: 0 | 1,
      need: number,
      used: number,
      hr: WindfoilStorageHeadroom,
      maxCap: number,
      align: number,
    ): boolean => {
      const cur = bufs[i]
      if (need <= cur.length) return true
      if (need > maxCap) return false
      const sub = used === cur.length ? cur : cur.subarray(0, used)
      let next: Float32Array | Uint32Array
      if (i === 0) {
        next = bufs[0] = allocC(sub as Float32Array, need, hr, maxCap)
        out.curveCapacityFloats = next.length
      } else {
        next = bufs[1] = allocR(sub as Uint32Array, need, hr, maxCap, align)
        out.rowCapacityUints = next.length
      }
      const old = attributes[i]!
      const attr = new StorageBufferAttribute(next, i === 0 ? curveComponents : 1)
      attributes[i] = attr
      ;(i === 0 ? curves : rows).value = attr
      disposeWindfoilStorage(renderer, old)
      return true
    }
    const out = {
      storageBytes: headroom
        ? curvesData.byteLength + rowsData.byteLength
        : data.curves.byteLength + data.rows.byteLength,
      curveCapacityFloats: curvesData.length,
      rowCapacityUints: rowsData.length,
      curves,
      rows,
      writeCurves: (off: number, src: Float32Array) => write(bufs[0], attributes[0]!, off, src),
      writeRows: (off: number, src: Uint32Array) => write(bufs[1], attributes[1]!, off, src),
      grow(
        needCurves: number,
        needRows: number,
        usedCurves: number,
        usedRows: number,
        hr: WindfoilStorageHeadroom,
      ): boolean {
        if (disposed) return false
        const [maxC, maxR, rowAlign] = cap(hr)
        if (needCurves > maxC || needRows > maxR) return false
        const ok =
          growAxis(0, needCurves, usedCurves, hr, maxC, curveComponents) &&
          growAxis(1, needRows, usedRows, hr, maxR, rowAlign)
        out.storageBytes = bufs[0].byteLength + bufs[1].byteLength
        return ok
      },
      dispose,
    }
    return out
  } catch (error) {
    dispose()
    throw error
  }
}

const VEC2_CURVES_SYM = Symbol.for('ultraTextVec2Curves')

export function createRetainedWindfoilStorage(
  renderer: WebGPURenderer,
  data: { curves: Float32Array; rows: Uint32Array },
  headroom?: WindfoilStorageHeadroom | false,
): RetainedWindfoilStorage {
  const isVec2 = (data as { readonly [VEC2_CURVES_SYM]?: boolean })[VEC2_CURVES_SYM] === true
  return createRetainedCurveStorage(
    renderer,
    data,
    isVec2 ? 'vec2' : 'vec4',
    isVec2 ? 2 : 4,
    headroom,
  )
}

export function createRetainedSlugStorage(
  renderer: WebGPURenderer,
  data: { curves: Float32Array; rows: Uint32Array },
  headroom?: WindfoilStorageHeadroom | false,
): RetainedSlugStorage {
  return createRetainedCurveStorage(renderer, data, 'vec4', 4, headroom)
}

function wrapStorage<
  T extends { storageBytes: number; curves: unknown; rows: unknown; dispose(): void },
>(retained: T): Pick<T, 'storageBytes' | 'curves' | 'rows' | 'dispose'> {
  return {
    storageBytes: retained.storageBytes,
    curves: retained.curves,
    rows: retained.rows,
    dispose: () => retained.dispose(),
  }
}

export function createWindfoilStorage(
  renderer: WebGPURenderer,
  data: { curves: Float32Array; rows: Uint32Array },
): WindfoilStorage & { storageBytes: number; dispose(): void } {
  return wrapStorage(createRetainedWindfoilStorage(renderer, data))
}

export function createSlugStorage(
  renderer: WebGPURenderer,
  data: { curves: Float32Array; rows: Uint32Array },
): SlugStorage & { storageBytes: number; dispose(): void } {
  return wrapStorage(createRetainedSlugStorage(renderer, data))
}

export type ResolvedOutlineRecord = ResolvedOutline

export function resolveOutlineRequestsFast(
  requests: readonly GlyphRequest[],
  options: WindfoilOptions & { readonly outlineProvider: WindfoilOutlineProvider },
  signal: AbortSignal,
  extensions: typeof WindfoilRequests | null,
): ResolvedOutline[] | Promise<ResolvedOutline[]> {
  const resolved = new Array<ResolvedOutline>(requests.length)
  let pending: Promise<void>[] | null = null
  try {
    for (let i = 0; i < requests.length; i++) {
      const request = requests[i]!
      const outline = extensions
        ? extensions.resolveShapeRequest(request, options, signal)
        : options.outlineProvider(request, signal)
      const wait = storeOutline(resolved, i, request, outline)
      if (wait) (pending ??= []).push(wait)
    }
    if (!pending) return resolved
    throwIfAborted(signal)
    return abortable(
      Promise.all(pending).then(() => resolved),
      signal,
    )
  } catch (error) {
    // A later provider can throw while earlier promises are still outstanding.
    if (pending) void Promise.allSettled(pending)
    throw error
  }
}

export interface PartitionedOutlines {
  readonly missing: ResolvedOutlineRecord[]
  readonly nonNull: (ResolvedOutlineRecord & {
    outline: NonNullable<ResolvedOutlineRecord['outline']>
  })[]
  readonly hasLayers: boolean
  readonly hasClipBox: boolean
}

export function partitionResolvedOutlines(
  resolved: readonly ResolvedOutlineRecord[],
): PartitionedOutlines {
  const missing: ResolvedOutlineRecord[] = []
  const nonNull: (ResolvedOutlineRecord & {
    outline: NonNullable<ResolvedOutlineRecord['outline']>
  })[] = []
  let hasLayers = false
  let hasClipBox = false
  for (const item of resolved) {
    const outline = item.outline
    if (outline === null) {
      missing.push(item)
    } else {
      nonNull.push(
        item as ResolvedOutlineRecord & { outline: NonNullable<ResolvedOutlineRecord['outline']> },
      )
      if (outline.layers !== undefined) hasLayers = true
      if (outline.clipBox !== undefined) hasClipBox = true
    }
  }
  return { missing, nonNull, hasLayers, hasClipBox }
}

export async function resolveOutlineRequests(
  requests: readonly GlyphRequest[],
  options: WindfoilOptions & { readonly outlineProvider: WindfoilOutlineProvider },
  signal: AbortSignal,
  extensions: typeof WindfoilRequests | null,
): Promise<ResolvedOutlineRecord[]> {
  return resolveOutlineRequestsFast(requests, options, signal, extensions)
}

export function collectMissingRequests(
  requests: readonly GlyphRequest[],
  covered: (key: string) => boolean,
): GlyphRequest[] {
  const missing: GlyphRequest[] = []
  let firstKey = ''
  let seen: Set<string> | null = null
  for (const req of requests) {
    const k = req.key
    if (k === firstKey || seen?.has(k) || covered(k)) continue
    if (firstKey === '') firstKey = k
    else {
      seen ??= new Set([firstKey])
      seen.add(k)
    }
    missing.push(req)
  }
  return missing
}

export function mergePreprocessStats<
  T extends {
    readonly paintLayers: number
    readonly uniqueGlyphs: number
    readonly monotonePieces: number
    readonly bandCount: number
    readonly bandedPieces: number
    readonly duplication: number
  },
>(current: T, delta: T, uniqueGlyphs: number): T {
  const monotonePieces = current.monotonePieces + delta.monotonePieces
  const bandedPieces = current.bandedPieces + delta.bandedPieces
  return {
    paintLayers: current.paintLayers + delta.paintLayers,
    uniqueGlyphs,
    monotonePieces,
    bandCount: current.bandCount + delta.bandCount,
    bandedPieces,
    duplication: monotonePieces > 0 ? bandedPieces / monotonePieces : current.duplication,
  } as T
}
