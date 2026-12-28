import { expect, it } from 'vitest'

import * as publicApi from '../src/index.js'
import * as threeSdf from '../src/three-sdf.js'

it('exposes only the five Three.js SDF primitives and keeps their public identities', () => {
  expect(Object.keys(threeSdf).sort()).toEqual([
    'SdfTextMaterial',
    'buildSdfAtlas',
    'collectDomSnapshot',
    'createBatchedGlyphGeometry',
    'rasterizeGlyphAtlas',
  ])
  for (const name of Object.keys(threeSdf) as (keyof typeof threeSdf)[]) {
    expect(threeSdf[name]).toBe(publicApi[name])
  }
})
