import { test } from 'node:test'
import assert from 'node:assert/strict'
import { formulaDag } from './formulaDag.ts'
import { formulaBands, grid } from './formulaBands.ts'
import { readingGraph } from './hipsEquations.ts'
import { correction } from './hipsLinearise.ts'

const near = (got, want, tol = 1e-9) => assert.ok(Math.abs(got - want) <= tol * Math.max(1, Math.abs(want)), `${got} vs ${want}`)

test('the grid holds both ends and n values', () => {
  assert.deepEqual(grid(1, 2, 3), [1, 1.5, 2])
  assert.equal(grid(1.82, 2.7, 33).length, 33)
  assert.equal(grid(1.82, 2.7, 33).at(-1), 2.7)
  assert.deepEqual(grid(2, 2, 10), [2])
})

test('our factor across the ceiling interval: ends of the interval, value at the chosen ceiling, White left out', () => {
  const dag = readingGraph({ hips_bc: 4.0238, volume_m3: 7.1136, mac: 10, ceiling: 2.2596 })
  const values = dag.state.values
  const bands = formulaBands(dag, values, { tinf: [1.8212, 2.7014] })
  // only what reads τ∞: u, k, τ_lin, BC_lin; τ, BC and White's side do not move
  assert.deepEqual(Object.keys(bands).sort(), ['bclin', 'k', 'tlin', 'u'])
  const tau = dag.state.outputs.tau
  // k falls as τ∞ rises, so its range is the two ends of the interval
  near(bands.k.lo, correction(tau, 2.7014))
  near(bands.k.hi, correction(tau, 1.8212))
  near(bands.k.value, correction(tau, values.tinf))
  assert.equal(bands.k.missing, 0)
  assert.equal(bands.k.samples, 33)
  near(bands.bclin.hi, bands.k.hi * dag.state.outputs.bc)
})

test('past the ceiling inside the interval: the samples with no value are counted, the rest bound the range', () => {
  const dag = readingGraph({ hips_bc: 4.0238, volume_m3: 7.1136, mac: 10, ceiling: 2.2596 })
  // a filter at τ 2.0: τ∞ below 2.0 has no factor
  const values = { ...dag.state.values, fabs: (2.0 * 100 * dag.state.values.area) / dag.state.values.vol }
  const b = formulaBands(dag, values, { tinf: [1.8, 2.7] }).k
  assert.ok(b.missing > 0 && b.missing < b.samples, `${b.missing} of ${b.samples}`)
  near(b.lo, correction(2.0, 2.7), 1e-6)
  assert.ok(b.hi > 10, 'the factor climbs without bound just above τ')
})

test('a formula that is not monotonic: the peak inside the range is found, not just the ends', () => {
  const dag = formulaDag({ y: { tex: String.raw`y = \tangle{x}(2 - x)`, args: ['x'], fn: (v) => v.x * (2 - v.x) } },
    { x: { value: 0.5, min_value: 0, max_value: 3, step: 0.01 } })
  const b = formulaBands(dag, dag.state.values, { x: [0, 2] }).y
  near(b.lo, 0)
  near(b.hi, 1)
  near(b.value, 0.75)
})

test('two ranged parameters sample their product; an unknown parameter or none at all gives nothing', () => {
  const dag = formulaDag({ z: { tex: String.raw`z = \tangle{a} + \tangle{b}`, args: ['a', 'b'], fn: (v) => v.a + v.b } },
    { a: { value: 1, min_value: 0, max_value: 5 }, b: { value: 1, min_value: 0, max_value: 5 } })
  const b = formulaBands(dag, dag.state.values, { a: [0, 1], b: [2, 4] }, { perAxis: 5 }).z
  assert.equal(b.samples, 25)
  near(b.lo, 2)
  near(b.hi, 5)
  assert.deepEqual(formulaBands(dag, dag.state.values, { nope: [0, 1] }), {})
  assert.deepEqual(formulaBands(dag, dag.state.values, {}), {})
})
