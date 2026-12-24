import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import fs from 'node:fs'
import test from 'node:test'

const crate = new URL('../../../../../research/ftir_hips_chem/pmf_rust/', import.meta.url)
test('the installed solver is built from the current source', () => {
  const record = JSON.parse(fs.readFileSync(new URL('./pmf5.build.json', import.meta.url), 'utf8'))
  const source = createHash('sha256')
  for (const name of ['Cargo.toml', 'Cargo.lock', 'src/lib.rs']) source.update(name + '\0').update(fs.readFileSync(new URL(name, crate)))
  assert.equal(source.digest('hex'), record.source_sha256, 'run research/ftir_hips_chem/pmf_rust/build_gallery.py')
  assert.equal(createHash('sha256').update(fs.readFileSync(new URL('./pmf5.wasm', import.meta.url))).digest('hex'), record.wasm_sha256)
})
