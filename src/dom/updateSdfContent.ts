import type { InstancedBufferGeometry, Mesh } from 'three/webgpu'

import type { DomLayoutSnapshot, SdfAtlas, SdfMotionOptions } from '../types.js'
import type { GlyphTextMaterial } from '../text/GlyphTextMaterial.js'
import { constantDepth, hasDecorations } from '../text/geometryUtils.js'
import { createGlyphGeometry } from '../text/glyphGeometry.js'
import * as updates from '../text/glyphUpdates.js'
import type { ContentExtrasController, StagedExtras } from './domExtras.js'
import type { SnapshotIncrementalPatch } from './snapshotIncremental.js'

interface RetainedContent {
  text: Mesh<InstancedBufferGeometry, GlyphTextMaterial>
  ce: ContentExtrasController | null
  animated: boolean
  omit: boolean
  svg: boolean
  prevSnapshot: DomLayoutSnapshot
  prevBackend: SdfAtlas
  prevAtlasSize: number
  canGeomOnly: boolean
  growable: boolean
  syncUniformDepth: (geometry: InstancedBufferGeometry) => void
  swapGeometry: (mesh: Mesh, geometry: InstancedBufferGeometry) => void
}

/**
 * @internal Stage retained SDF edits and direct reflow. The replacement
 * geometry and all decorations must be ready before swapping.
 */
export function updateSdfContent(
  {
    text,
    ce,
    animated,
    omit,
    svg,
    prevSnapshot,
    prevBackend,
    prevAtlasSize,
    canGeomOnly,
    growable,
    syncUniformDepth,
    swapGeometry,
  }: RetainedContent,
  nextSnapshot: DomLayoutSnapshot,
  nextBackend: SdfAtlas,
  liveMotion: SdfMotionOptions,
  patch: SnapshotIncrementalPatch | null,
): { growable: boolean; canGeomOnly: boolean } {
  const textMaterial = text.material
  const strength = liveMotion.strength ?? 18
  const hasValidPatch = patch != null
  const sameAtlasLayout =
    nextBackend === prevBackend ||
    (nextBackend.texture === prevBackend.texture &&
      nextBackend.bakeSize === prevBackend.bakeSize &&
      nextBackend.width === prevBackend.width &&
      nextBackend.height === prevBackend.height)
  const runInc = (p: SnapshotIncrementalPatch) =>
    updates.updateIncrementalGlyphContent(text.geometry, {
      snapshot: nextSnapshot,
      atlas: nextBackend,
      motionPadding: strength,
      ...p,
    })
  const runGeom = () =>
    updates.updateGlyphGeometry(text.geometry, nextSnapshot, nextBackend, strength, undefined, true)
  const drawable = (key: string): boolean => nextBackend.glyphs.has(key)
  let stagedExtras: StagedExtras | null = null
  let built: { geometry: InstancedBufferGeometry; maxSequence: number } | null = null
  const releaseStaged = (): void => {
    const b = built
    built = null
    b?.geometry.dispose()
    const s = stagedExtras
    stagedExtras = null
    s?.dispose()
  }
  let colorOnly = false
  let maxSequence: number | null
  try {
    maxSequence =
      hasValidPatch &&
      sameAtlasLayout &&
      (!ce ||
        (nextSnapshot.rects === prevSnapshot.rects &&
          !ce.decMesh() &&
          !hasDecorations(nextSnapshot)))
        ? patch.geometryOnly && canGeomOnly
          ? runGeom()
          : runInc(patch)
        : null
    if (maxSequence !== null) {
      colorOnly = Boolean(
        (patch as SnapshotIncrementalPatch & { readonly colorOnly?: boolean }).colorOnly,
      )
    } else {
      const decorationsFit = ce ? ce.decorationsFit(nextSnapshot, drawable) : true
      const hasClipAttr = text.geometry.hasAttribute('sdfClip')
      const hasMetaAttr = text.geometry.hasAttribute('sdfMeta')
      const resolvedConstZ =
        !hasMetaAttr && omit
          ? hasValidPatch
            ? patch.constZ
            : constantDepth(nextSnapshot.glyphs)
          : undefined
      const attrsCompatible =
        (hasClipAttr || omit) && (hasMetaAttr || (omit && resolvedConstZ !== null))
      const geomOpts = { omitUnclipped: omit, omitZeroMeta: omit, headroom: growable }
      const skipDrawable = !nextSnapshot.textShaping && !svg
      const cap =
        (text.geometry.getAttribute('sdfRect') as { count?: number } | undefined)?.count ?? 0
      const oversizedAllDrawable =
        skipDrawable &&
        nextSnapshot.glyphs.length > cap &&
        nextSnapshot.requests.every((r) => drawable(r.key))
      const glyphsFit =
        attrsCompatible &&
        decorationsFit &&
        !oversizedAllDrawable &&
        updates.glyphContentFits(
          text.geometry,
          nextSnapshot,
          nextBackend,
          undefined,
          skipDrawable,
          geomOpts,
        )
      if (!glyphsFit) {
        if (nextSnapshot.glyphs.length > cap) growable = true
        const createOpts = { ...geomOpts, headroom: growable }
        built = createGlyphGeometry(
          nextSnapshot,
          nextBackend,
          strength,
          undefined,
          resolvedConstZ !== undefined ? { ...createOpts, constZ: resolvedConstZ } : createOpts,
        )
      }
      if (ce) {
        stagedExtras = ce.prepare(
          nextSnapshot,
          built?.geometry ?? text.geometry,
          animated,
          liveMotion,
          built?.maxSequence ?? textMaterial.maxSequence.value,
          decorationsFit,
          drawable,
        )
      }
      if (built) {
        swapGeometry(text, built.geometry)
        maxSequence = built.maxSequence
        built = null
      } else {
        maxSequence = hasValidPatch && sameAtlasLayout ? runInc(patch) : null
        if (maxSequence === null) {
          const geometryOnly =
            canGeomOnly &&
            updates.canUpdateGeometryOnly(
              prevSnapshot,
              nextSnapshot,
              prevBackend,
              nextBackend,
              prevAtlasSize,
            )
          maxSequence = geometryOnly ? runGeom() : null
        }
        maxSequence ??= updates.updateGlyphContent(
          text.geometry,
          nextSnapshot,
          nextBackend,
          strength,
          undefined,
          true,
        )
        if (maxSequence === null) {
          throw new Error('DomSdf: glyph buffers changed during the update')
        }
      }
    }
    if (!colorOnly) {
      textMaterial.maxSequence.value = maxSequence
      syncUniformDepth(text.geometry)
      canGeomOnly = true
    }
    if (stagedExtras) {
      ce!.commit(
        stagedExtras,
        nextSnapshot,
        text.geometry,
        animated,
        liveMotion,
        textMaterial.maxSequence.value,
        drawable,
        swapGeometry,
      )
      stagedExtras = null
    }
  } catch (error) {
    releaseStaged()
    throw error
  }
  return { growable, canGeomOnly }
}
