import { buildTier1JfaWgsl } from './jfaWgslCore.js'
import { buildFallbackJfaWgsl } from './jfaWgslFallback.js'

export { buildTier1JfaWgsl }

export function buildJfaWgsl(
  workgroupSize: 8 | 16,
  directStore: boolean,
  includeTiled = true,
  includeWideTiled = includeTiled,
): string {
  if (directStore && !(includeTiled && includeWideTiled)) {
    return buildTier1JfaWgsl(workgroupSize, includeTiled)
  }
  return buildFallbackJfaWgsl(workgroupSize, directStore, includeTiled, includeWideTiled)
}
