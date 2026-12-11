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
    push(STRING)
    push(len)
    let index = 0
    for (; index + 1 < len; index += 2) {
      push(value.charCodeAt(index) + value.charCodeAt(index + 1) * 65536)
    }
    if (index < len) push(value.charCodeAt(index))
  } else {
    push(STRING_ID)
    push(id)
  }
  return id
}

function walk(value: unknown): void {
  // `+ 0` folds -0 into 0: both lay out the same.
  if (typeof value === 'number') push(value + 0)
  else if (typeof value === 'string') walkString(value)
  else if (typeof value === 'boolean') push(value ? TRUE : FALSE)
  else if (typeof value === 'object' && value !== null) {
    push(OPEN)
    if (Array.isArray(value)) {
      for (let index = 0, length = value.length; index < length; index++) walk(value[index])
    } else {
      const record = value as Record<string, unknown>
      for (const key in record) {
        if (Object.hasOwn(record, key)) {
          const item = record[key]
          if (item !== undefined) {
            walkString(key)
            walk(item)
          }
        }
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
  // Requests select retained glyph data separately through atlasSignature.
  const root = snapshot as unknown as Record<string, unknown>
  for (const key in root) {
    if (key !== 'requests' && Object.hasOwn(root, key)) {
      const item = root[key]
      if (item !== undefined) {
        walkString(key)
        walk(item)
      }
    }
  }
  flush()
  strings.clear()
  const out1 = (h1 ^ Math.imul(h3, 0x85ebca6b)) >>> 0
  const out2 = (h2 ^ Math.imul(h4, 0xc2b2ae35)) >>> 0
  return `${out1}:${out2}`
}
