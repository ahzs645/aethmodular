import { test } from 'node:test'
import assert from 'node:assert/strict'
import { correction, linearise, saturate } from './hipsLinearise.ts'
import { ceilingThrough, derivationNumbers } from './hipsLineariseSteps.ts'

const near = (got, want, tol = 1e-9) => assert.ok(Math.abs(got - want) <= tol * Math.max(1, Math.abs(want)), `${got} vs ${want}`)
const A = 0.03721331444759207

test('the derivation, step by step, on the worked filter (ETAD-0019 at τ∞ 2.26)', () => {
  const tau = 0.96642, c = 2.2596, bc = 4.7957
  const d = derivationNumbers({ tau, ceiling: c, bc, a: A })
  // 1–3: τ_lin = aL is the proportional depth that the curve maps back onto the measured τ
  near(saturate(d.tauLin, c), tau)
  // 2: τ(1 + aL/τ∞) = aL, and 3: τ = aL(1 − τ/τ∞)
  near(tau * (1 + d.tauLin / c), d.tauLin)
  near(d.tauLin * d.rest, tau)
  // 4: aL = τ/(1 − τ/τ∞), and L at IMPROVE's light-filter a
  near(d.tauLin, tau / (1 - tau / c))
  near(d.loading * A, d.tauLin)
  // 5: k = τ_lin/τ = 1/(1 − τ/τ∞)
  near(d.k, d.tauLin / tau)
  near(d.k, 1 / d.rest)
  // 6: BC_lin = k·BC
  near(d.bcLin, d.k * bc)
  // 7: dτ_lin/dτ = 1/(1 − τ/τ∞)² = k², checked against a central difference of the inverse
  const h = 1e-6
  near(d.gain, (linearise(tau + h, c) - linearise(tau - h, c)) / (2 * h), 1e-6)
  near(d.gain, d.k ** 2)
  // the numbers the page shows
  assert.equal(d.k.toFixed(2), '1.75')
  assert.equal(d.tauLin.toFixed(3), '1.689')
  assert.equal(d.bcLin.toFixed(2), '8.38')
  assert.equal(d.past, false)
})

test('at or past the ceiling the curve has no answer', () => {
  const d = derivationNumbers({ tau: 1.2, ceiling: 1.1, bc: 5, a: A })
  assert.equal(d.past, true)
  assert.ok(Number.isNaN(d.tauLin) && Number.isNaN(d.k) && Number.isNaN(d.bcLin) && Number.isNaN(d.gain))
})

test('the ceiling through a point on the factor curve is the curve that passes there', () => {
  for (const c of [1.3, 1.8212, 2.2596, 2.7014, 3.9]) for (const tau of [0.3, 0.97, 1.2]) {
    if (tau >= c) continue
    near(ceilingThrough(tau, correction(tau, c)), c)
  }
  // held to the page's range: a flat point gives the highest ceiling, a steep one the lowest
  assert.equal(ceilingThrough(1.2, 1), 4)
  assert.equal(ceilingThrough(1.2, 0.95), 4)
  assert.equal(ceilingThrough(0.5, 1.01), 4)
  assert.equal(ceilingThrough(0.9, 100), 1)
})
