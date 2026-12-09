import { test } from 'node:test'
import assert from 'node:assert/strict'
import { attenuation, dualSpotK, loadingCorrected, loadingGraph } from './aethEquations.ts'
import { carbonGraph } from './carbonEquations.ts'
import { demingSlope, macGraph } from './macEquations.ts'

const near = (got, want, tol = 1e-6) => assert.ok(Math.abs(got - want) <= tol * Math.max(1, Math.abs(want)), `${got} vs ${want}`)

test('aethalometer: the dual-spot k makes both spots agree, and recovers the k that loaded them', () => {
  const k = 0.005, bc = 6, atn1 = 40, atn2 = 13.3
  const bc1 = bc * (1 - k * atn1), bc2 = bc * (1 - k * atn2)
  near(dualSpotK(bc1, atn1, bc2, atn2), k)
  near(loadingCorrected(bc1, k, atn1), loadingCorrected(bc2, k, atn2))
  near(attenuation(Math.exp(-0.4)), 40)
  assert.ok(Number.isNaN(loadingCorrected(5, 0.03, 40)))
  const o = loadingGraph().state.outputs
  near(o.atn1, 40.0477, 1e-4); near(o.kds, 0.0049941, 1e-4); near(o.bcds, 6.0, 1e-3); near(o.bck, 4.8 / (1 - 0.005 * o.atn1))
})

test('carbon: EC_TOR − EC_TOT is the pyrolysis difference, and the composed error adds up as ftir_48 reports', () => {
  const dag = carbonGraph({ ec_tor: 3.118, op_tor: 0.878, op_tot: 2.559, mse_tor: 11.734, mse_delta: 4.053, minus_2cov: -7.073 })
  const o = dag.state.outputs
  near(o.ector, 3.118); near(o.delta, o.ector - o.ectot); near(o.delta, 2.559 - 0.878)
  near(o.composed, 8.715, 1e-3)
})

test('MAC: with λ moving as MAC² the MAC for slope 1 does not depend on the starting MAC; with λ held it does', () => {
  const dag = macGraph({ sums: { sff: 20000, syy: 1000, sfy: 4000 }, mac0: 10, lambda0: 3 })
  const at = (mac) => dag.compute({ ...dag.state.values, mac }).outputs
  near(at(6).mac1, at(14).mac1)
  assert.ok(at(6).mac1fix - at(14).mac1fix > 0.1)
  near(at(10).beta, demingSlope(200, 1000, 400, 3))
})
