import { execSync } from 'node:child_process'
import { mkdtempSync, readFileSync, readdirSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

import { checkPackage, createPackageFromTarballData } from '@arethetypeswrong/core'

function pack() {
  const dir = mkdtempSync(join(tmpdir(), 'attw-'))
  try {
    // Keep prepack enabled and the temporary archive outside the working tree.
    execSync('npm pack --loglevel=error', {
      env: { ...process.env, npm_config_pack_destination: dir },
      stdio: ['ignore', 'ignore', 'inherit'],
    })
    const [archive] = readdirSync(dir).filter((name) => name.endsWith('.tgz'))
    if (!archive) throw new Error('npm pack produced no tarball')
    return readFileSync(join(dir, archive))
  } finally {
    rmSync(dir, { recursive: true, force: true })
  }
}

const data = process.argv[2] ? readFileSync(process.argv[2]) : pack()
const result = await checkPackage(createPackageFromTarballData(new Uint8Array(data)))
if (!result.types) throw new Error('Missing type declarations in packed package')

// Match attw's esm-only profile, retaining problems without a resolution kind.
const problems = result.problems.filter(
  ({ resolutionKind }) => resolutionKind !== 'node10' && resolutionKind !== 'node16-cjs',
)
if (problems.length) {
  console.error(problems)
  process.exitCode = 1
} else {
  console.log('attw: checked ESM declarations for', Object.keys(result.entrypoints).join(', '))
}
