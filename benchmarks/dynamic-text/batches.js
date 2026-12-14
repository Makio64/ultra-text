import assert from 'node:assert/strict'
import { Matrix4, Texture } from 'three/webgpu'
import { BatchedMSDFText, parseMSDFFont } from 'three-blocks/msdf-text'
import {
  createBatchedGlyphGeometry,
  updateBatchedGlyphPlacement,
  updateBatchedGlyphPositions,
} from '../../dist/index.js'

// Shared fixed-width metrics. This benchmark begins after glyph layout and atlas creation.
const characters = [...'V0123456789']
const glyphs = new Map(
  characters.map((character, index) => [
    character,
    {
      character,
      key: character,
      fontKey: 'mono',
      u0: index / 16,
      u1: (index + 1) / 16,
      v0: 0,
      v1: 1,
      planeX0: 0,
      planeY0: 0,
      planeX1: 1,
      planeY1: 1,
      advance: 1,
      descent: 0,
    },
  ]),
)

const font = parseMSDFFont({
  atlas: { width: 16, height: 1, size: 1 },
  glyphs: characters.map((character, i) => ({
    unicode: character.codePointAt(0),
    advance: 1,
    planeBounds: [0, 0, 1, 1],
    atlasBounds: [i, 0, i + 1, 1],
  })),
})

function snapshot(text) {
  const clip = [0, 0, text.length, 1]
  return {
    width: text.length,
    height: 1,
    blocks: [{ left: 0, firstBaseline: 1, linePitch: 1, width: text.length, clip }],
    glyphs: [...text].map((glyphKey, index) => ({
      glyphKey,
      fontSize: 1,
      originX: index,
      lineBottom: 1,
      advance: 1,
      block: 0,
      breakBefore: 'none',
      color: [1, 1, 1, 1],
      clip,
      sequence: index,
      z: 0,
    })),
    rects: [],
    requests: [],
    lineCount: 1,
    atlasSignature: 'mono',
  }
}

export function ultraBatch(labels) {
  const texture = new Texture()
  const atlas = { texture, glyphs, width: 16, height: 1, bakeSize: 1, pxRange: 1, mode: 'cpu' }
  const { geometry } = createBatchedGlyphGeometry(
    labels.map(snapshot),
    atlas,
    labels.map(() => ({})),
    0,
  )
  const attribute = geometry.getAttribute('sdfGroupTransforms')
  const position = [0, 0, 0]
  const placement = { position }

  return {
    attribute,
    glyphCount: geometry.instanceCount,
    move({ ids, xyz, start }) {
      if (ids.length === 1) {
        position[0] = xyz[0]
        position[1] = xyz[1]
        position[2] = xyz[2]
        updateBatchedGlyphPlacement(geometry, ids[0], placement)
      } else updateBatchedGlyphPositions(geometry, xyz, start ?? ids, ids.length)
    },
    translationOffset: (id) => id * 8,
    dispose() {
      geometry.dispose()
      texture.dispose()
    },
  }
}

export function blocksBatch(labels) {
  const texture = new Texture()
  const batch = new BatchedMSDFText({
    font,
    map: texture,
    maxTextCount: labels.length,
    maxGlyphCount: labels.reduce((sum, label) => sum + label.length, 0),
  })
  for (const [i, text] of labels.entries()) assert.equal(batch.addText({ text }), i)
  batch.update()
  const matrix = new Matrix4()

  return {
    // Inspect the pinned version's private attribute to simulate Three's upload bookkeeping.
    attribute: batch._matrixBuffer,
    glyphCount: batch.geometry.instanceCount,
    move({ ids, xyz }) {
      for (let i = 0; i < ids.length; i++) {
        matrix.setPosition(xyz[i * 3], xyz[i * 3 + 1], xyz[i * 3 + 2])
        batch.setMatrixAt(ids[i], matrix)
      }
    },
    translationOffset: (id) => id * 16 + 12,
    dispose() {
      batch.dispose()
      texture.dispose()
    },
  }
}
