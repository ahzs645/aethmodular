/** The browser solvers against the Python ones on one synthetic problem. tests/test_pmf_parity.py makes and checks the fixture. */
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import test from 'node:test'
import { makeSolver } from './fixedPmf.ts'
import { fitShapes, projection } from './sitePmf.ts'

const f = JSON.parse(readFileSync(new URL('../../../../tests/fixtures/pmf_parity.json', import.meta.url), 'utf8'))
const rows = a => a.map(row => new Float64Array(row))
const x = rows(f.x), h = rows(f.h), se = new Float64Array(f.se)
const near = (a, b, relative, absolute = 0) =>
  assert.ok(Math.abs(a - b) <= relative * Math.abs(b) + absolute, `${a} differs from ${b}`)

test('fixed profiles give the amplitudes of SciPy NNLS, also with zeros and signed absorbance', () => {
  const k = [100, 200, 300], volume = 7.2
  const solve = makeSolver(h, se, k), project = projection(h, se)
  for (const [i, row] of [...x, new Float64Array(f.zero)].entries()) {
    const fit = solve(row, volume)
    let error = 0, norm = 0
    row.forEach((v, j) => {
      error += (v - f.nnls[i].reduce((sum, g, a) => sum + g * h[a][j], 0)) ** 2
      norm += v * v
    })
    f.nnls[i].forEach((g, a) => {
      near(fit.coef[a], g, 1e-9, 1e-12)
      near(fit.mass[a], g * k[a] / volume, 1e-9, 1e-12)
    })
    near(fit.residual, Math.sqrt(error / norm), 1e-9)
    near(project(row, norm).residual, fit.residual, 1e-12)
  }
})

for (const [loss, objective] of Object.entries(f.objective)) {
  test(`training reaches the ${loss} objective of src/pmf/solver.py at a plateau`, () => {
    const trials = [1, 10, 100].map(seed => fitShapes(x, se, 3, loss === 'huber', seed, () => {}, 6000).trial)
    assert.ok(trials.every(t => t.plateau))
    near(Math.min(...trials.map(t => t.objective)), objective, 1e-6)
  })
}

test('src/pmf/study.py follows the browser training step by step', () => {
  const { profiles, trial } = fitShapes(x, se, 3, false, 1, () => {}, 6000)
  assert.deepEqual([trial.seed, trial.steps, trial.plateau], [f.shapes.trial.seed, f.shapes.trial.steps, f.shapes.trial.plateau])
  near(trial.objective, f.shapes.trial.objective, 1e-10)
  profiles.forEach((row, i) => row.forEach((v, j) => near(v, f.shapes.profiles[i][j], 1e-8, 1e-10)))
})
