import { test } from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { centredSums, macGraph } from './macEquations.ts'
import { deming } from './stats.ts'

const near = (got, want, tol = 1e-6) => assert.ok(Math.abs(got - want) <= tol * Math.max(1, Math.abs(want)), `${got} vs ${want}`)

test('the graph reproduces the published Addis Deming slope, and λ ∝ MAC² keeps the MAC for slope 1 fixed', () => {
  const lin = JSON.parse(readFileSync(new URL('../../public/data/hips_linearise/linearise.json', import.meta.url), 'utf8'))
  const fs = lin.filters.filter((f) => f.ftir != null)
  const sums = centredSums(fs.map((f) => f.hips_bc * lin.mac), fs.map((f) => f.ftir))
  assert.equal(sums.n, lin.fit_measured.n)
  const dag = macGraph({ sums, mac0: lin.mac, lambda0: lin.lambda })
  near(dag.state.outputs.beta, lin.fit_measured.slope, 1e-4)
  near(dag.state.outputs.beta, deming(fs.map((f) => f.hips_bc), fs.map((f) => f.ftir), lin.lambda).slope)
  const at = (mac) => dag.compute({ ...dag.state.values, mac }).outputs
  near(at(6).mac1, at(14).mac1)
  assert.ok(at(6).mac1fix - at(14).mac1fix > 0.3)
  near(at(lin.mac).mac1, at(lin.mac).mac1fix)
})

