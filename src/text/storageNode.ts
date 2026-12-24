import type { StorageBufferAttribute, StorageBufferNode } from 'three/webgpu'
import { storage } from 'three/tsl'

/**
 * `storage()` for a typed attribute on every supported Three.js. r187 takes the element count as a
 * third argument and reads zero without it; r188 dropped the argument and reads the attribute.
 */
export function attributeStorage<T extends string>(
  attribute: StorageBufferAttribute,
  type: T,
): StorageBufferNode<T> {
  const make = storage as unknown as (
    value: StorageBufferAttribute,
    type: string,
    count: number,
  ) => StorageBufferNode<T>
  return make(attribute, type, attribute.count)
}
