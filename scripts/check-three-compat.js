import { execFileSync } from 'node:child_process'
import {
  cpSync,
  existsSync,
  mkdirSync,
  mkdtempSync,
  readdirSync,
  readFileSync,
  rmSync,
  symlinkSync,
  writeFileSync,
} from 'node:fs'
import { tmpdir } from 'node:os'
import { dirname, join, resolve } from 'node:path'

const root = resolve(import.meta.dirname, '..')

function run(command, args, cwd = root) {
  execFileSync(command, args, { cwd, stdio: 'inherit' })
}

function binPath(name) {
  return join(root, 'node_modules', '.bin', process.platform === 'win32' ? `${name}.cmd` : name)
}

function readJson(filePath) {
  return JSON.parse(readFileSync(filePath, 'utf8'))
}

function resolveCommonRepoRoot() {
  try {
    const commonDir = execFileSync('git', ['rev-parse', '--git-common-dir'], {
      cwd: root,
      encoding: 'utf8',
      stdio: ['ignore', 'pipe', 'ignore'],
    }).trim()
    if (!commonDir) return null
    const resolved = resolve(root, commonDir)
    return dirname(resolved)
  } catch {
    return null
  }
}

function findAlternateThreeDir() {
  const envDir = process.env.THREE_COMPAT_DIR?.trim()
  if (envDir) {
    const resolved = resolve(root, envDir)
    if (!existsSync(join(resolved, 'package.json'))) {
      throw new Error(`THREE_COMPAT_DIR does not contain a three package: ${resolved}`)
    }
    return resolved
  }

  const ownThreeDir = resolve(root, 'node_modules', 'three')
  const candidates = [resolve(root, '../ultra-text/node_modules/three')]
  const commonRepoRoot = resolveCommonRepoRoot()
  if (commonRepoRoot && commonRepoRoot !== root) {
    candidates.push(resolve(commonRepoRoot, '../ultra-text/node_modules/three'))
  }
  for (const candidate of candidates) {
    if (candidate !== ownThreeDir && existsSync(join(candidate, 'package.json'))) return candidate
  }
  return null
}

function verifyBuiltEntryImports(cwd) {
  const script = `
    const entries = ['./dist/index.js', './dist/vanilla.js', './dist/slug.js', './dist/slug-vanilla.js', './dist/mini.js'];
    for (const entry of entries) {
      const mod = await import(entry);
      if (!mod || Object.keys(mod).length === 0) {
        throw new Error('Empty exports for ' + entry);
      }
    }
    const main = await import('./dist/index.js');
    for (const name of ['DomSdf', 'DomText', 'Text', 'SdfTextMaterial', 'buildSdfAtlas', 'createGlyphGeometry', 'createBatchedGlyphGeometry']) {
      if (typeof main[name] !== 'function') {
        throw new Error('Missing expected export ' + name + ' from ./dist/index.js');
      }
    }
    const slug = await import('./dist/slug.js');
    for (const name of ['DomSlug', 'SlugText', 'SlugMaterial']) {
      if (typeof slug[name] !== 'function') {
        throw new Error('Missing expected export ' + name + ' from ./dist/slug.js');
      }
    }
    const mini = await import('./dist/mini.js');
    for (const name of ['DomText', 'Text']) {
      if (typeof mini[name] !== 'function') {
        throw new Error('Missing expected export ' + name + ' from ./dist/mini.js');
      }
    }
  `
  run(process.execPath, ['--input-type=module', '-e', script], cwd)
}

function stageNodeModules(stageDir, altThreeDir) {
  const srcNodeModules = join(root, 'node_modules')
  const dstNodeModules = join(stageDir, 'node_modules')
  mkdirSync(dstNodeModules, { recursive: true })
  const symlinkType = process.platform === 'win32' ? 'junction' : 'dir'

  for (const entry of readdirSync(srcNodeModules)) {
    if (entry === 'three') continue
    if (entry === '@types') {
      const srcTypes = join(srcNodeModules, '@types')
      const dstTypes = join(dstNodeModules, '@types')
      mkdirSync(dstTypes, { recursive: true })
      const altTypesThree = resolve(altThreeDir, '../@types/three')
      for (const typeEntry of readdirSync(srcTypes)) {
        const target =
          typeEntry === 'three' && existsSync(join(altTypesThree, 'package.json'))
            ? altTypesThree
            : join(srcTypes, typeEntry)
        symlinkSync(target, join(dstTypes, typeEntry), symlinkType)
      }
      continue
    }
    symlinkSync(join(srcNodeModules, entry), join(dstNodeModules, entry), symlinkType)
  }

  symlinkSync(altThreeDir, join(dstNodeModules, 'three'), symlinkType)
}

function runAgainstAlternateThree(altThreeDir) {
  const altPkg = readJson(join(altThreeDir, 'package.json'))
  const altVersion = String(altPkg.version ?? 'unknown')
  console.log(
    `\n[three-compat] Verifying against alternate three@${altVersion} (${altThreeDir})...`,
  )

  const stageDir = mkdtempSync(join(tmpdir(), 'ultra-text-three-compat-'))
  try {
    for (const file of [
      'package.json',
      'tsconfig.json',
      'tsconfig.build.json',
      'vite.config.ts',
      'vitest.config.ts',
    ]) {
      cpSync(join(root, file), join(stageDir, file))
    }
    cpSync(join(root, 'src'), join(stageDir, 'src'), { recursive: true })

    mkdirSync(join(stageDir, 'tests'), { recursive: true })
    cpSync(join(root, 'tests/three-compat.test.ts'), join(stageDir, 'tests/three-compat.test.ts'))
    cpSync(join(root, 'tests/slug.test.ts'), join(stageDir, 'tests/slug.test.ts'))
    cpSync(join(root, 'tests/sdf-shaders.test.ts'), join(stageDir, 'tests/sdf-shaders.test.ts'))
    cpSync(join(root, 'tests/helpers'), join(stageDir, 'tests/helpers'), { recursive: true })
    cpSync(join(root, 'tests/fixtures'), join(stageDir, 'tests/fixtures'), { recursive: true })

    symlinkSync(
      join(root, 'scripts'),
      join(stageDir, 'scripts'),
      process.platform === 'win32' ? 'junction' : 'dir',
    )

    stageNodeModules(stageDir, altThreeDir)

    writeFileSync(
      join(stageDir, 'tsconfig.compat.json'),
      JSON.stringify(
        {
          extends: './tsconfig.json',
          compilerOptions: {
            types: ['node'],
          },
          include: [
            'src/**/*.ts',
            'tests/three-compat.test.ts',
            'tests/slug.test.ts',
            'tests/sdf-shaders.test.ts',
            'tests/helpers/shader-renderer.ts',
            'tests/helpers/multi-target.ts',
            ...(existsSync(join(root, 'tests/fixtures/wgsl-functions-reference.ts'))
              ? ['tests/fixtures/wgsl-functions-reference.ts']
              : []),
          ],
        },
        null,
        2,
      ),
    )

    run(binPath('vite'), ['build'], stageDir)
    run(binPath('tsc'), ['-p', 'tsconfig.build.json'], stageDir)
    run(binPath('tsc'), ['-p', 'tsconfig.compat.json', '--noEmit'], stageDir)

    run(binPath('vitest'), ['run', 'tests/three-compat.test.ts', 'tests/slug.test.ts'], stageDir)

    const baseline = readJson(join(stageDir, 'tests/fixtures/sdf-shader-baseline.json'))
    if (altVersion === baseline.three) {
      run(binPath('vitest'), ['run', 'tests/sdf-shaders.test.ts'], stageDir)
    } else if (/^0\.187\./.test(altVersion) || process.env.THREE_COMPAT_INCLUDE_SHADERS === '1') {
      run(
        binPath('vitest'),
        [
          'run',
          'tests/sdf-shaders.test.ts',
          '-t',
          'SDF shader text by tone|SDF quad trim|SDF wireframe|SDF custom fill|SDF custom vertex|SDF effects underlay|SDF beauty discard-free',
        ],
        stageDir,
      )
    }
    verifyBuiltEntryImports(stageDir)

    console.log(`[three-compat] three@${altVersion} passed!`)
  } finally {
    rmSync(stageDir, { recursive: true, force: true })
  }
}

const repoThreePkg = readJson(join(root, 'node_modules', 'three', 'package.json'))
console.log(`[three-compat] Verifying against repo three@${repoThreePkg.version}...`)

run(binPath('vite'), ['build'])
run(binPath('tsc'), ['-p', 'tsconfig.build.json'])
run(binPath('tsc'), ['-p', 'tsconfig.json', '--noEmit'])
run(binPath('tsc'), ['-p', 'tsconfig.node.json', '--noEmit'])
run(binPath('vitest'), [
  'run',
  'tests/three-compat.test.ts',
  'tests/slug.test.ts',
  'tests/sdf-shaders.test.ts',
])
verifyBuiltEntryImports(root)
console.log(`[three-compat] repo three@${repoThreePkg.version} passed!`)

const altThreeDir = findAlternateThreeDir()
if (altThreeDir) {
  runAgainstAlternateThree(altThreeDir)
} else {
  console.log(
    '[three-compat] No sibling ../ultra-text/node_modules/three or THREE_COMPAT_DIR found; skipping external Three.js check.',
  )
}
