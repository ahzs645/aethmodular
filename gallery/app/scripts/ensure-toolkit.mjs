#!/usr/bin/env node
/**
 * GraphKit and geo-toolkit are pinned in gallery/packages and linked by package.json.
 * Each link resolves to the package’s compiled dist/ and its own node_modules. Both
 * must exist before Vite runs. npm install / npm ci run this as postinstall; run it by hand after
 * moving the submodule pointer:
 *
 *   node scripts/ensure-toolkit.mjs           install + build when dist/ is missing or older than src/
 *   node scripts/ensure-toolkit.mjs --force   always rebuild
 */
import { execSync } from 'node:child_process'
import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const packages = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../../packages')
const force = process.argv.includes('--force')

/** newest mtime under a directory (files only) */
function newest(dir) {
  let t = 0
  for (const e of fs.readdirSync(dir, { withFileTypes: true })) {
    const p = path.join(dir, e.name)
    t = Math.max(t, e.isDirectory() ? newest(p) : fs.statSync(p).mtimeMs)
  }
  return t
}

for (const [name, entry] of [['geo-toolkit', 'styles.css'], ['graph-kit', 'react/SweepPlot.js']]) {
  const dir = path.join(packages, name)
  if (!fs.existsSync(path.join(dir, 'package.json')) ||
      (name === 'geo-toolkit' && !fs.existsSync(path.join(dir, 'src/graph-kit/package.json')))) {
    console.error(`${name} submodule is missing. From the repository root run git submodule update --init --recursive gallery/packages/${name}`)
    process.exit(1)
  }
  const run = cmd => execSync(cmd, { cwd: dir, stdio: 'inherit' })
  const dist = path.join(dir, 'dist')
  const lock = fs.statSync(path.join(dir, 'package-lock.json')).mtimeMs
  const installed = path.join(dir, 'node_modules/.package-lock.json')
  const install = force || !fs.existsSync(installed) || lock > fs.statSync(installed).mtimeMs
  if (install) run('npm ci --no-audit --no-fund')
  const changed = Math.max(newest(path.join(dir, 'src')), lock,
    ...['package.json', 'tsconfig.json'].map(file => fs.statSync(path.join(dir, file)).mtimeMs))
  if (install || !fs.existsSync(path.join(dist, entry)) || changed > newest(dist)) run('npm run build')
  else console.log(`${name}: dist is current`)
}
