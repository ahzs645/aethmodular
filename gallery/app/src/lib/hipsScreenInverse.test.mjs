// White 2025's screen model inverted (lib/hipsPattern twoZoneInverse), the inverse the gallery's "White α screen"
// linearised view uses (lib/hipsLinearise curveFactor). Source only: the reference numbers are export_hips_warren.two_zone
// inverted with scipy brentq (xtol 1e-15), pasted here so no export is read.
import assert from 'node:assert/strict'
import { test } from 'node:test'
import * as P from './hipsPattern.ts'
import { curveFactor, correction, parseHipsAlpha, parseHipsModel } from './hipsLinearise.ts'

const near = (a, b, d, m) => assert.ok(Math.abs(a - b) <= d, `${m ?? ''}: ${a} vs ${b}`)

// [alpha, tau, x] from Python: optimize.brentq(lambda x: two_zone(x, a) - t, t, 1000, xtol=1e-15, rtol=1e-15)
const PYTHON = [
  [10, 0.3, 0.32204720660604363],
  [10, 0.8, 1.0293922429505777],
  [10, 1.4, 2.8483127497683793],
  [3, 0.5, 0.5254816746531454],
  [14.6, 1.1, 1.9104606984006625],
  [30, 2.5, 28.938801968316547],
]

test('matches the Python model, inverted with brentq', () => {
  for (const [a, t, x] of PYTHON) near(P.twoZoneInverse(t, a), x, 1e-9 * Math.max(1, x), `α ${a}, τ ${t}`)
})

test('round trip to 1e-9 over the control\'s range and beyond', () => {
  for (const a of [1.01, 1.5, 2, 5, 10, 14.6, 20, 30, 100]) {
    for (const t of [-0.3, -0.01, 1e-6, 0.01, 0.1, 0.45, 0.97, 1.4, 2, 3, 5]) {
      const x = P.twoZoneInverse(t, a)
      assert.ok(Number.isFinite(x), `α ${a} has an answer at τ ${t}`)
      near(P.twoZone(x, a), t, 1e-9, `α ${a}, τ ${t}`)
      assert.ok(x >= t - 1e-12, `never under τ: α ${a}, τ ${t}`)
    }
    for (const x of [0.02, 0.5, 2, 8]) near(P.twoZoneInverse(P.twoZone(x, a), a), x, 1e-9 * Math.max(1, x), `x ${x}, α ${a}`)
  }
})

test('α = 1 is Beer–Lambert, and the factor starts at 1 and grows with τ', () => {
  for (const t of [0, 0.2, 1.3, 4]) assert.equal(P.twoZoneInverse(t, 1), t)
  assert.equal(P.twoZoneFactor(0, 10), 1)
  near(P.twoZoneFactor(1e-7, 10), 1, 1e-6)
  let prev = 1
  for (const t of [0.1, 0.3, 0.6, 1, 1.5, 2.5]) { const k = P.twoZoneFactor(t, 10); assert.ok(k > prev, `τ ${t}`); prev = k }
  // a more contrasted screen corrects more
  assert.ok(P.twoZoneFactor(0.8, 20) > P.twoZoneFactor(0.8, 10))
})

test('only the fully pixelated screen has a limit, −ln(1 − h) = 1.016', () => {
  near(P.pixelationLimit(), 1.0161, 1e-4)
  assert.ok(Number.isNaN(P.twoZoneInverse(1.02, Infinity)))
  assert.ok(Number.isNaN(P.twoZoneInverse(P.pixelationLimit(), Infinity)))
  for (const t of [0.1, 0.5, 0.9, 1.01]) near(P.twoZone(P.twoZoneInverse(t, Infinity), P.FULL_ALPHA), t, 1e-6, `τ ${t}`)
  // past the limit, a large but finite α still answers, far out
  assert.ok(P.twoZoneInverse(1.2, 1e4) > 100)
  assert.ok(Number.isNaN(P.twoZoneInverse(NaN, 10)))
  assert.ok(Number.isNaN(P.twoZoneInverse(0.5, 0.5)))
})

test('the table inverse the meeting page used agrees with the exact one', () => {
  const m = P.screenModel('a', '', '', 10)
  for (const t of [0.2, 0.7, 1.3, 2.2]) near(m.invert(t), P.twoZoneInverse(t, 10), 2e-3, `τ ${t}`)
})

test('the gallery view picks the model: our ceiling or White\'s screen', () => {
  near(curveFactor(0.8, { model: 'ceiling', ceiling: 2.2596, alpha: 10 }), correction(0.8, 2.2596), 1e-15)
  near(curveFactor(0.8, 2.2596), correction(0.8, 2.2596), 1e-15)
  near(curveFactor(0.8, { model: 'alpha', ceiling: 2.2596, alpha: 10 }), 1.0293922429505777 / 0.8, 1e-9)
  // our curve has no answer at its ceiling; the screen always has one
  assert.ok(Number.isNaN(curveFactor(2.3, { model: 'ceiling', ceiling: 2.2596, alpha: 10 })))
  assert.ok(Number.isFinite(curveFactor(2.3, { model: 'alpha', ceiling: 2.2596, alpha: 10 })))
  assert.equal(parseHipsModel('alpha'), 'alpha')
  assert.equal(parseHipsModel('nonsense'), 'ceiling')
  assert.equal(parseHipsModel(null), 'ceiling')
  assert.equal(parseHipsAlpha('14.6'), 14.6)
  assert.equal(parseHipsAlpha(''), 10)
  assert.equal(parseHipsAlpha('0.5'), 10)
})
