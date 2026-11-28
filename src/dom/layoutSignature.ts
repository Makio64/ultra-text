import type { DomLayoutSnapshot } from '../types.js'

// The walk below writes the capture's values as float64 words into this small buffer, which
// is hashed in one tight loop whenever it fills: about 2.5 times faster than mixing each value
// through a closure, and nothing larger than these 16 KB stays allocated.
const WORDS = 2048
const words = new Float64Array(WORDS)
const bits = new Int32Array(words.buffer)
const strings = new Map<string, number>()
let count = 0
let h1 = 0
let h2 = 0
let h3 = 0
let h4 = 0

// Markers for what is not a number; values this large never occur in a capture.
const STRING = -1e300
const STRING_ID = -2e300
const TRUE = -3e300
const FALSE = -4e300
const OPEN = -5e300
const CLOSE = -6e300
const OTHER = -7e300

function flush(): void {
  let a0 = h1
  let b0 = h2
  let a1 = h3
  let b1 = h4
  for (let index = 0, end = count * 2; index < end; index += 2) {
    const v0 = bits[index]!
    const v1 = bits[index + 1]!
    a0 = Math.imul(a0 ^ v0, 16777619)
    b0 = Math.imul(b0 ^ v0, 1597334677)
    a1 = Math.imul(a1 ^ v1, 16777619)
    b1 = Math.imul(b1 ^ v1, 1597334677)
  }
  h1 = a0
  h2 = b0
  h3 = a1
  h4 = b1
  count = 0
}

function push(value: number): void {
  if (count === WORDS) flush()
  words[count++] = value
}

function walkString(value: string): number {
  let id = strings.get(value)
  if (id === undefined) {
    id = strings.size
    strings.set(value, id)
    const len = value.length
    const packed = (len + 1) >> 1
    if (len < 128) {
      if (count + 2 + packed > WORDS) flush()
      words[count++] = STRING
      words[count++] = len
      let index = 0
      for (; index + 1 < len; index += 2) {
        words[count++] = value.charCodeAt(index) + value.charCodeAt(index + 1) * 65536
      }
      if (index < len) words[count++] = value.charCodeAt(index)
    } else {
      push(STRING)
      push(len)
      let index = 0
      for (; index + 1 < len; index += 2) {
        push(value.charCodeAt(index) + value.charCodeAt(index + 1) * 65536)
      }
      if (index < len) push(value.charCodeAt(index))
    }
  } else {
    if (count > WORDS - 2) flush()
    words[count++] = STRING_ID
    words[count++] = id
  }
  return id
}

function walk(value: unknown): void {
  // `+ 0` folds -0 into 0: both lay out the same.
  if (typeof value === 'number') {
    if (count === WORDS) flush()
    words[count++] = value + 0
  } else if (typeof value === 'string') walkString(value)
  else if (typeof value === 'boolean') push(value ? TRUE : FALSE)
  else if (typeof value === 'object' && value !== null) {
    push(OPEN)
    // Capture records have a fixed schema and stable declaration order.
    // Field names are identical across captures; only their values matter.
    if (Array.isArray(value)) {
      const length = value.length
      if (length > 0 && typeof value[0] === 'number') {
        if (count + length > WORDS) flush()
        for (let index = 0; index < length; index++) words[count++] = (value[index] as number) + 0
      } else {
        for (let index = 0; index < length; index++) walk(value[index])
      }
    } else {
      const record = value as Record<string, unknown>
      for (const key in record) {
        if (Object.hasOwn(record, key)) walk(record[key])
      }
    }
    push(CLOSE)
  } else push(OTHER)
}

/** Hash the capture directly, without allocating its much larger JSON string. */
export function layoutSignatureOf(snapshot: DomLayoutSnapshot): string {
  h1 = 0x811c9dc5
  h2 = 0x811c9dc5 ^ 0x5bd1e995
  h3 = 0x9e3779b9 | 0
  h4 = 0x85ebca6b | 0
  count = 0
  strings.clear()
  const glyphs = snapshot.glyphs
  push(glyphs.length)
  let prevKey: string | undefined
  let prevKeyId = -1
  let prevClip: readonly [number, number, number, number] | undefined
  let pClip0 = 0
  let pClip1 = 0
  let pClip2 = 0
  let pClip3 = 0
  let prevColor: readonly [number, number, number, number] | undefined
  let pColor0 = 0
  let pColor1 = 0
  let pColor2 = 0
  let pColor3 = 0
  for (let index = 0, length = glyphs.length; index < length; index++) {
    const g = glyphs[index]!
    const { clip, color } = g
    const glyphKey = g.glyphKey
    if (glyphKey === prevKey) {
      if (count > WORDS - 2) flush()
      words[count++] = STRING_ID
      words[count++] = prevKeyId
    } else {
      prevKeyId = walkString((prevKey = glyphKey))
    }
    let sameClip = index > 0 && clip === prevClip
    let c0 = 0
    let c1 = 0
    let c2 = 0
    let c3 = 0
    if (!sameClip) {
      c0 = clip[0] + 0
      c1 = clip[1] + 0
      c2 = clip[2] + 0
      c3 = clip[3] + 0
      sameClip = index > 0 && c0 === pClip0 && c1 === pClip1 && c2 === pClip2 && c3 === pClip3
    }
    let sameColor = index > 0 && color === prevColor
    let col0 = 0
    let col1 = 0
    let col2 = 0
    let col3 = 0
    if (!sameColor) {
      col0 = color[0] + 0
      col1 = color[1] + 0
      col2 = color[2] + 0
      col3 = color[3] + 0
      sameColor =
        index > 0 && col0 === pColor0 && col1 === pColor1 && col2 === pColor2 && col3 === pColor3
    }
    const breakBefore: string = g.breakBefore
    let flags =
      breakBefore === 'none' ? 0 : breakBefore === 'soft' ? 1 : breakBefore === 'hard' ? 2 : 3
    if (sameClip) flags |= 4
    if (sameColor) flags |= 8
    const shapeGroup = g.shapeGroup
    const decorationWidth = g.decorationWidth
    const baselineOffset = g.baselineOffset
    const switchEm = g.switchEm
    const gapBefore = g.gapBefore
    const decorations = g.decorations
    const snap = g.snap
    const motionOrigin = g.motionOrigin
    if (shapeGroup !== undefined) flags |= 16
    if (decorationWidth !== undefined) flags |= 32
    if (baselineOffset !== undefined) flags |= 64
    if (switchEm !== undefined) flags |= 128
    if (gapBefore !== undefined) flags |= 256
    if (decorations !== undefined) flags |= 512
    if (snap !== undefined) flags |= 1024
    if (motionOrigin !== undefined) flags |= 2048
    if (count === WORDS) flush()
    words[count++] = flags
    if ((flags & 3) === 3) walkString(breakBefore)
    if (count > WORDS - 26) flush()
    words[count++] = g.fontSize + 0
    words[count++] = g.originX + 0
    words[count++] = g.lineBottom + 0
    words[count++] = g.advance + 0
    words[count++] = g.block + 0
    words[count++] = g.sequence + 0
    words[count++] = g.z + 0
    if (!sameClip) {
      words[count++] = pClip0 = c0
      words[count++] = pClip1 = c1
      words[count++] = pClip2 = c2
      words[count++] = pClip3 = c3
      prevClip = clip
    }
    if (!sameColor) {
      words[count++] = pColor0 = col0
      words[count++] = pColor1 = col1
      words[count++] = pColor2 = col2
      words[count++] = pColor3 = col3
      prevColor = color
    }
    if (shapeGroup !== undefined) words[count++] = shapeGroup + 0
    if (decorationWidth !== undefined) words[count++] = decorationWidth + 0
    if (baselineOffset !== undefined) words[count++] = baselineOffset + 0
    if (switchEm !== undefined) words[count++] = switchEm + 0
    if (gapBefore !== undefined) words[count++] = gapBefore + 0
    if (snap !== undefined) {
      words[count++] = snap[0] + 0
      words[count++] = snap[1] + 0
    }
    if (motionOrigin !== undefined) {
      words[count++] = motionOrigin[0] + 0
      words[count++] = motionOrigin[1] + 0
      words[count++] = motionOrigin[2] + 0
    }
    if (decorations !== undefined) walk(decorations)
  }
  const blocks = snapshot.blocks
  push(blocks.length)
  for (let index = 0, length = blocks.length; index < length; index++) {
    const b = blocks[index]!
    const bClip = b.clip
    if (count > WORDS - 10) flush()
    words[count++] = b.left + 0
    words[count++] = b.firstBaseline + 0
    words[count++] = b.linePitch + 0
    words[count++] = b.width + 0
    words[count++] = bClip[0] + 0
    words[count++] = bClip[1] + 0
    words[count++] = bClip[2] + 0
    words[count++] = bClip[3] + 0
    let bFlags = 0
    if (b.direction !== undefined) bFlags |= 1
    if (b.textAlign !== undefined) bFlags |= 2
    if (b.textAlignLast !== undefined) bFlags |= 4
    words[count++] = bFlags
    if (b.direction !== undefined) walkString(b.direction)
    if (b.textAlign !== undefined) walkString(b.textAlign)
    if (b.textAlignLast !== undefined) walkString(b.textAlignLast)
  }
  const rects = snapshot.rects
  push(rects.length)
  for (let index = 0, length = rects.length; index < length; index++) {
    const r = rects[index]!
    const rr = r.rect
    const rc = r.color
    if (count > WORDS - 12) flush()
    words[count++] = rr[0] + 0
    words[count++] = rr[1] + 0
    words[count++] = rr[2] + 0
    words[count++] = rr[3] + 0
    words[count++] = rc[0] + 0
    words[count++] = rc[1] + 0
    words[count++] = rc[2] + 0
    words[count++] = rc[3] + 0
    words[count++] = r.radius + 0
    words[count++] = r.z + 0
    words[count++] = r.receiveShadow ? TRUE : FALSE
  }
  // Requests select retained glyph data separately through atlasSignature.
  const root = snapshot as unknown as Record<string, unknown>
  for (const key in root) {
    if (
      key !== 'requests' &&
      key !== 'glyphs' &&
      key !== 'blocks' &&
      key !== 'rects' &&
      Object.hasOwn(root, key)
    ) {
      walk(root[key])
    }
  }
  flush()
  strings.clear()
  const out1 = (h1 ^ Math.imul(h3, 0x85ebca6b)) >>> 0
  const out2 = (h2 ^ Math.imul(h4, 0xc2b2ae35)) >>> 0
  return `${out1}:${out2}`
}
