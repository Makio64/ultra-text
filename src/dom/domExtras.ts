import { Mesh, type Group, type InstancedBufferGeometry } from 'three/webgpu'

import {
  canUpdateDecorationGeometry,
  createDecorationGeometry,
  TextDecorationMaterial,
  updateDecorationGeometry,
} from '../text/decorations.js'
import { createRectGeometry, rectContentFits, updateRectGeometry } from '../text/rectGeometry.js'
import { createRectMaterial } from '../text/RectMaterial.js'
import type { GlyphTextMaterial } from '../text/GlyphTextMaterial.js'
import type { DomLayoutSnapshot, SdfMotionOptions } from '../types.js'

export interface ExtrasOptions {
  readonly textShaping?: 'auto' | 'none' | 'browser'
  readonly side?: GlyphTextMaterial['side']
  readonly vertex?: unknown
  readonly castShadow?: boolean
  readonly shadowFloor?: number
  readonly renderBundle?: boolean
}

export interface StagedExtras {
  readonly plain: InstancedBufferGeometry | null
  readonly receivers: InstancedBufferGeometry | null
  readonly decorations:
    readonly [InstancedBufferGeometry | null, TextDecorationMaterial | null] | null
  dispose(): void
}

export interface ContentExtrasController {
  readonly decMesh: () => Mesh<InstancedBufferGeometry, TextDecorationMaterial> | null
  setMotion(change: SdfMotionOptions): void
  updateDec(
    layout: DomLayoutSnapshot,
    textGeo: InstancedBufferGeometry,
    animated: boolean,
    liveMotion: SdfMotionOptions,
    maxSequence: number,
    drawable: (key: string) => boolean,
  ): void
  fitsLayout(snapshot: DomLayoutSnapshot): boolean
  decorationsFit(snapshot: DomLayoutSnapshot, drawable: (key: string) => boolean): boolean
  prepare(
    snapshot: DomLayoutSnapshot,
    textGeo: InstancedBufferGeometry,
    animated: boolean,
    liveMotion: SdfMotionOptions,
    maxSequence: number,
    decorationsFit: boolean,
    drawable: (key: string) => boolean,
  ): StagedExtras
  commit(
    staged: StagedExtras,
    snapshot: DomLayoutSnapshot,
    textGeo: InstancedBufferGeometry,
    animated: boolean,
    liveMotion: SdfMotionOptions,
    maxSequence: number,
    drawable: (key: string) => boolean,
    swapGeometry: (mesh: Mesh, geometry: InstancedBufferGeometry) => void,
  ): void
}

export function createContentExtras(
  snapshot: DomLayoutSnapshot,
  textGeo: InstancedBufferGeometry,
  group: Group,
  ownedMeshes: Mesh[],
  options: ExtrasOptions,
  animated: () => boolean,
  motion: SdfMotionOptions,
  maxSequence: number,
  drawable: (key: string) => boolean,
): ContentExtrasController {
  const materialMotion = (live: SdfMotionOptions): SdfMotionOptions | false =>
    animated() ? live : false
  let decorations: Mesh<InstancedBufferGeometry, TextDecorationMaterial> | null = null
  let prevRects = snapshot.rects

  const prepareDecorations = (
    layout: DomLayoutSnapshot,
    liveMotion: SdfMotionOptions,
    nextTextGeo: InstancedBufferGeometry,
    nextSequence: number,
    canDraw: (key: string) => boolean,
  ): readonly [InstancedBufferGeometry | null, TextDecorationMaterial | null] => {
    const geometry = createDecorationGeometry(
      layout,
      nextTextGeo,
      canDraw,
      liveMotion.strength ?? 18,
    )
    try {
      return [
        geometry,
        geometry && !decorations
          ? new TextDecorationMaterial({
              textShaping: options.textShaping ?? 'none',
              side: options.side,
              vertex: options.vertex as never,
              motion: materialMotion(liveMotion),
              maxSequence: nextSequence,
            })
          : null,
      ]
    } catch (error) {
      geometry?.dispose()
      throw error
    }
  }

  const commitDecorations = (
    [geometry, material]: readonly [InstancedBufferGeometry | null, TextDecorationMaterial | null],
    liveMotion: SdfMotionOptions,
    seqValue: number,
  ): void => {
    if (!geometry) {
      if (decorations) {
        group.remove(decorations)
        ownedMeshes.splice(ownedMeshes.indexOf(decorations), 1)
        decorations.geometry.dispose()
        decorations.material.dispose()
        decorations = null
      }
      return
    }
    if (decorations) {
      const previous = decorations.geometry
      decorations.geometry = geometry
      previous.dispose()
      if (animated()) decorations.material.setMotion(liveMotion)
      decorations.material.maxSequence.value = seqValue
    } else {
      decorations = new Mesh(geometry, material!)
      decorations.name = 'ultra-text text decorations'
      decorations.castShadow = options.castShadow !== false
      decorations.renderOrder = 3
      decorations.frustumCulled = false
      group.add(decorations)
      ownedMeshes.push(decorations)
    }
  }

  const updateDec = (
    layout: DomLayoutSnapshot,
    textGeom: InstancedBufferGeometry,
    isAnim: boolean,
    liveMotion: SdfMotionOptions,
    seqValue: number,
    canDraw: (key: string) => boolean,
  ): void => {
    if (!decorations) return
    if (
      updateDecorationGeometry(
        decorations.geometry,
        layout,
        textGeom,
        canDraw,
        liveMotion.strength ?? 18,
      )
    ) {
      if (isAnim) decorations.material.setMotion(liveMotion)
      decorations.material.maxSequence.value = seqValue
      return
    }
    commitDecorations(
      prepareDecorations(layout, liveMotion, textGeom, seqValue, canDraw),
      liveMotion,
      seqValue,
    )
  }

  const addRects = (receiver: boolean, name: string): Mesh | null => {
    const geometry = createRectGeometry(snapshot, receiver)
    if (!geometry) return null
    let mesh: Mesh
    try {
      mesh = new Mesh(geometry, createRectMaterial(receiver, options.shadowFloor))
    } catch (error) {
      geometry.dispose()
      throw error
    }
    mesh.name = name
    mesh.receiveShadow = receiver
    mesh.frustumCulled = true
    mesh.renderOrder = 0
    mesh.matrixAutoUpdate = false
    mesh.updateMatrix()
    group.add(mesh)
    ownedMeshes.push(mesh)
    return mesh
  }

  const initialDecorations = prepareDecorations(snapshot, motion, textGeo, maxSequence, drawable)
  if (initialDecorations[0]) commitDecorations(initialDecorations, motion, maxSequence)
  const plainRects = addRects(false, 'ultra-text DOM rectangles')
  const receivers = addRects(true, 'ultra-text shadow receivers')
  // Three.js draws a render bundle's children as they stand here, without sorting them.
  if (options.renderBundle)
    group.children.sort((a, b) => a.renderOrder - b.renderOrder || a.id - b.id)
  const rectPairs: readonly (readonly [Mesh | null, boolean])[] = [
    [plainRects, false],
    [receivers, true],
  ]

  return {
    decMesh: () => decorations,
    setMotion(change) {
      decorations?.material.setMotion(change)
    },
    updateDec,
    fitsLayout(nextSnapshot) {
      return rectPairs.every(
        ([mesh, recv]) =>
          nextSnapshot.rects.some((r) => r.receiveShadow === recv) === (mesh !== null),
      )
    },
    decorationsFit(nextSnapshot, canDraw) {
      return canUpdateDecorationGeometry(decorations?.geometry ?? null, nextSnapshot, canDraw)
    },
    prepare(nextSnapshot, nextTextGeo, _isAnim, liveMotion, nextSequence, decFits, canDraw) {
      let plain: InstancedBufferGeometry | null = null
      let rec: InstancedBufferGeometry | null = null
      let dec: readonly [InstancedBufferGeometry | null, TextDecorationMaterial | null] | null =
        null
      const dispose = (): void => {
        plain?.dispose()
        rec?.dispose()
        dec?.[0]?.dispose()
        dec?.[1]?.dispose()
      }
      try {
        if (nextSnapshot.rects !== prevRects) {
          const buildRect = (mesh: Mesh | null, recv: boolean): InstancedBufferGeometry | null =>
            mesh && !rectContentFits(mesh.geometry as InstancedBufferGeometry, nextSnapshot, recv)
              ? createRectGeometry(nextSnapshot, recv)
              : null
          plain = buildRect(plainRects, false)
          rec = buildRect(receivers, true)
        }
        if (!decFits)
          dec = prepareDecorations(nextSnapshot, liveMotion, nextTextGeo, nextSequence, canDraw)
      } catch (error) {
        dispose()
        throw error
      }
      return { plain, receivers: rec, decorations: dec, dispose }
    },
    commit(staged, nextSnapshot, nextTextGeo, isAnim, liveMotion, seqValue, canDraw, swap) {
      if (staged.decorations) commitDecorations(staged.decorations, liveMotion, seqValue)
      else updateDec(nextSnapshot, nextTextGeo, isAnim, liveMotion, seqValue, canDraw)
      if (nextSnapshot.rects !== prevRects) {
        for (const [mesh, recv] of rectPairs) {
          const next = recv ? staged.receivers : staged.plain
          if (mesh && next) swap(mesh, next)
          else if (mesh)
            updateRectGeometry(mesh.geometry as InstancedBufferGeometry, nextSnapshot, recv)
        }
        prevRects = nextSnapshot.rects
      }
    },
  }
}
