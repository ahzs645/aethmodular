import { test } from 'node:test'
import assert from 'node:assert/strict'
import { curveGraph, readingGraph } from './hipsEquations.ts'

// reference values from the Python pipeline (scripts/hips_loading.py, reference_closure.py; White Eq. 15 by brentq)
const near = (got, want, tol = 2e-5) => assert.ok(Math.abs(got - want) <= tol * Math.max(1, Math.abs(want)), `${got} vs ${want}`)

test('reading one filter: ETAD-0017 at τ∞ 2.26, α 10', () => {
  const dag = readingGraph({ hips_bc: 4.0238, volume_m3: 7.1136, mac: 10, ceiling: 2.2596 })
  assert.deepEqual([dag.state.values.fabs, dag.state.values.vol, dag.state.values.tinf], [40.2, 7.11, 2.26])
  const o = dag.state.outputs
  const want = { tau: 0.80969, bc: 4.02, u: 0.35827, k: 1.55829, tlin: 1.26174, bclin: 6.26433, w: 6.742, xw: 1.04680, kw: 1.29284, bcw: 5.19721 }
  for (const [k, v] of Object.entries(want)) near(o[k], v)
})

test('past the ceiling our factor has no answer; White still does', () => {
  const dag = readingGraph({ hips_bc: 4.0238, volume_m3: 7.1136, mac: 10, ceiling: 2.2596 })
  const { outputs } = dag.compute({ ...dag.state.values, fabs: 200, vol: 40 })
  assert.equal(outputs.k, null)
  assert.equal(outputs.bclin, null)
  assert.ok(outputs.kw > 1)
})

test('the forward curve and where the two models meet', () => {
  const dag = curveGraph({ a_per_ug: 0.037213, area: 3.53, ceiling: 2.2596 })
  assert.equal(dag.state.values.sigma, 13.1)
  const o = dag.state.outputs
  const want = { a: 0.0371105, x: 1.48442, tau: 0.895943, tauw: 1.018795, vc: 0.884956, vw: 0.411563, teq: 4.85952, pix: 1.016111 }
  for (const [k, v] of Object.entries(want)) near(o[k], v)
})
