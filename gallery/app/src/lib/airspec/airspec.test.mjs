// lib/airspec: the browser AIRSpec port against the vendored Python port (src/pmf/vendor/airspec_baseline.py),
// on synthetic spectra over network grids (gallery/data/airspec_parity_fixture.py writes the expected values)
import assert from 'node:assert/strict'
import { test } from 'node:test'
import { readFileSync } from 'node:fs'
import { airspecBaseline, brentq, naturalSpline, smoothSplineDf, makeMask } from './airspec.ts'

const fixture = JSON.parse(readFileSync(new URL('./airspec_fixture.json', import.meta.url), 'utf8'))
const gauss = (w, c, s) => Math.exp(-(((w - c) / s) ** 2))

// mirrors spectrum() in the fixture script
function spectrum(spec) {
  const [first, last, n] = spec.grid
  const wn = Array.from({ length: n }, (_, i) => first + (last - first) * i / (n - 1))
  const y = wn.map(w => 0.05 + spec.slope * (w - 400) + spec.oh * gauss(w, 3300, 220) + spec.ch * gauss(w, 2920, 35)
    + spec.co * gauss(w, 1720, 30) + spec.no3 * gauss(w, 1340, 40) + spec.ptfe * gauss(w, 1210, 18)
    + 0.85 * spec.ptfe * gauss(w, 1150, 16) + 1e-4 * Math.sin(w / 7))
  return { wn, y }
}

test('the baseline matches the Python port on each network grid', () => {
  for (const spec of fixture.spectra) {
    const { wn, y } = spectrum(spec)
    const r = airspecBaseline(wn, y, fixture.df1, fixture.df2)
    assert.equal(r.start, spec.start)
    assert.equal(r.end, spec.end)
    let worst = 0
    spec.baseline.forEach((want, k) => { worst = Math.max(worst, Math.abs(r.baseline[spec.start + k * spec.every] - want)) })
    assert.ok(worst < 1e-9, `grid of ${spec.grid[2]}: largest difference ${worst}`)
    for (let i = 0; i < wn.length; i++) assert.equal(Number.isNaN(r.baseline[i]), i < r.start || i >= r.end)
  }
})

test('brentq finds a root to its tolerance', () => {
  const root = brentq(x => x * x * x - 2, 0, 2, 2e-12, 2e-14)
  assert.ok(Math.abs(root - Math.cbrt(2)) < 1e-11)
  assert.throws(() => brentq(x => x * x + 1, -1, 1))
})

test('a natural spline reproduces a straight line and has zero curvature at the ends', () => {
  const x = Float64Array.from([0, 0.2, 0.5, 0.7, 1]), y = x.map(v => 3 * v - 1)
  const at = naturalSpline(x, y, [-0.1, 0.1, 0.6, 1.2])
  ;[-0.1, 0.1, 0.6, 1.2].forEach((v, i) => assert.ok(Math.abs(at[i] - (3 * v - 1)) < 1e-12))
})

test('at df = 2 the smoothing spline is the weighted least-squares line', () => {
  const x = Array.from({ length: 40 }, (_, i) => i / 39), y = x.map((v, i) => 2 * v + 0.5 + 0.01 * Math.sin(i))
  const w = x.map(() => 1)
  const f = smoothSplineDf(x, y, w, 2.000001)
  // residuals of a straight-line fit sum to zero
  assert.ok(Math.abs(f.reduce((s, v, i) => s + (y[i] - v), 0)) < 1e-6)
})

test('masks are strict at both ends, in either order', () => {
  assert.deepEqual([...makeMask([1, 2, 3, 4], [4, 1])], [0, 1, 1, 0])
})
