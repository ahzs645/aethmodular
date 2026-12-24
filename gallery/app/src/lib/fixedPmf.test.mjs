import { test } from 'node:test'
import assert from 'node:assert/strict'
import { followWeights, coefficients, auditFits, bandErrors, fixedFields, identifyRun, profileArea, projectPack, qualityLimit, within } from './fixedPmf.ts'
import { compareSite, readModel, trainSite, trainingSet } from './sitePmf.ts'
import { fixture } from '../../tests/fixedPmfFixture.mjs'

test('fixed PMF uses weighted NNLS, then converts amplitudes to organic matter per volume', () => {
  const run = projectPack(fixture())
  const [ref, alt] = run.byId.get('TEST-0001').fits
  assert.deepEqual(ref.coef, [2, 0, 0, 0, 2])
  assert.ok(Math.abs(alt.coef[0] - 1.4) < 1e-12)
  assert.deepEqual(ref.mass, [3, 0, 0, 0, 2])
  assert.equal(ref.residual, Math.sqrt(3 / 15))
  assert.ok(within(ref, ref.residual - 1e-15))
  assert.equal(within(ref, .4), false)
  const row = limit => fixedFields(run, 0, limit).rows['TEST-0001']
  assert.deepEqual(row(.5), [ref.residual, 5, 1, ...ref.mass, .6, 0, 0, 0, .4])
  assert.deepEqual(row(.4), [ref.residual, 5, 0, ...ref.mass, .6, 0, 0, 0, .4])
  assert.equal(fixedFields(run, 1, .5).rows['TEST-0001'][1], alt.total)
})

test('flat scans leave residual and shares undefined', () => {
  const run = projectPack(fixture({ x: Array(6).fill(0) }))
  assert.equal(within(run.byId.get('TEST-0001').fits[0], 1), false)
  assert.deepEqual(fixedFields(run, 0, 1).rows['TEST-0001'], [null, 0, null, 0, 0, 0, 0, 0, null, null, null, null, null])
})

test('rejects incomplete scans, duplicate physical filters and invalid weights or volumes', () => {
  for (const bytes of [fixture().slice(0, -1), fixture({ duplicate: true }), fixture({ se: 0 }),
    fixture({ volume: 0 }), fixture({ x: [1, 2, 3, 4, 5, NaN] })]) {
    assert.throws(() => projectPack(bytes), /Invalid PMF file/)
  }
})

test('model identity is independent of scans but follows the weighting', async () => {
  const a = await identifyRun(projectPack(fixture()))
  const b = await identifyRun(projectPack(fixture({ volume: 3 })))
  const c = await identifyRun(projectPack(fixture({ se: 3 })))
  assert.match(a.version, /^[a-f0-9]{64}$/)
  assert.equal(a.version, b.version)
  assert.notEqual(a.version, c.version)
  assert.equal(a.alternative, 'Alternative')
})

test('quality rules choose thresholds independently from the weighting and audit flips at one cutoff', () => {
  const run = projectPack(fixture())
  const samples = [...run.byId.values()]
  assert.equal(qualityLimit(run.weights, 1, 'Reference', 8), .5)
  assert.equal(qualityLimit(run.weights, 0, 'Alternative', 8), .6)
  assert.equal(qualityLimit(run.weights, 0, 'Own limit', 8), .5)
  assert.equal(qualityLimit(run.weights, 1, 'Custom', 8), .08)
  const a = auditFits(samples, 0, .46), b = auditFits(samples, 1, .46)
  assert.deepEqual([a.gained, a.lost, b.gained, b.lost], [1, 0, 0, 1])
  assert.deepEqual(a.changed, samples)
  assert.equal(auditFits([], 1, .46).rate, null)
})

test('normalization skips the gap and error shares use the full observed grid and per-scan offset', () => {
  assert.equal(profileArea([2298, 2300, 2500, 2501], [2, 4, 1, 3]), 8)
  const run = { grid: [1500, 1520, 1600, 1700, 2900, 3300, 4000], profiles: [[0, 0, 0, 0, 1, 0, 0]] }
  const scan = { x: [1, 1, 2, 4, 0, 0], start: 1, fits: [{ coef: [2] }] }
  assert.deepEqual(bandErrors(run, scan, 0), [0, .4, .4, .1])
  assert.deepEqual(bandErrors(run, { ...scan, x: [0, 0, 0, 2, 0, 0] }, 0), [null, null, null, null])
})


test('generalized projection solves 2, 5 and 7 factors on boundary faces', () => {
  for (const rank of [2, 5, 7]) {
    const h = Array.from({ length: rank }, (_, i) => Float64Array.from({ length: rank }, (_, j) => Number(j === i)))
    const solve = coefficients(h, new Float64Array(rank).fill(2))
    assert.deepEqual(solve(Float64Array.from({ length: rank }, (_, i) => i - 1)), h.map((_, i) => Math.max(0, i - 1)))
    assert.deepEqual(solve(new Float64Array(rank).fill(0)), h.map(() => 0))
  }
})

function localFixture() {
  const run = projectPack(fixture())
  const sample = run.byId.get('TEST-0001')
  run.byId.clear()
  run.grid.set([1590, 1655, 1680, 1710, 2840, 2860])
  for (let i = 0; i < 16; i++) {
    const id = 'ZAPR-' + String(i).padStart(4, '0')
    const x = new Float64Array([.1, .2 + i % 4, .4, .1, i / 3, i / 4])
    run.byId.set(id, { ...sample, id: id + '-1', date: i < 13 ? '2023-08-01' : '2024-01-02', x })
  }
  run.byId.set('ETAD-0200', { ...sample, id: 'ETAD-0200-1', ref: true })
  run.byId.set('ETAD-0300', { ...sample, id: 'ETAD-0300-1', ref: false })
  return identifyRun(run)
}

const localSettings = { site: 'ZAPR', year: '2023', rank: '2', loss: 'Quadratic', screen: 'Upper 85%',
  starts: '3', budget: '600', blanks: 'Reference' }

test('site training is reproducible, screened only on early observations and isolated from later or archived filters', async () => {
  const run = await localFixture()
  const { rows, screened } = trainingSet(run, localSettings)
  assert.equal(screened, 2)
  assert.equal(rows.length, 11)
  const first = await trainSite(run, localSettings, () => {})
  assert.equal(first.trials.length, 3)
  assert.equal(first.trials[first.best].objective, Math.min(...first.trials.map(s => s.objective)))
  run.byId.get('ZAPR-0015').x.fill(10)
  const reordered = Object.fromEntries(Object.entries(localSettings).reverse())
  const next = await trainSite(run, reordered, () => {})
  assert.deepEqual(first, next)
  assert.equal(first.profiles.every(h => Math.abs(h.reduce((a,b) => a+b) - 1) < 1e-12), true)
  const pairs = compareSite(run, first)
  assert.deepEqual([...pairs.keys()], ['ZAPR-0013', 'ZAPR-0014', 'ZAPR-0015', 'ETAD-0300'])
  assert.equal(pairs.get('ZAPR-0013').length, 2)
  assert.equal(pairs.get('ZAPR-0013')[0].localCoef.length, 2)
  assert.equal(pairs.get('ZAPR-0013')[0].addisCoef.length, 5)
  const restored = await readModel(run, JSON.stringify(first))
  assert.deepEqual(compareSite(run, restored), pairs)
  first.profiles[0][0] += .2
  await assert.rejects(readModel(run, JSON.stringify(first)), /intact site model/)
  await assert.rejects(trainSite(run, { ...localSettings, blanks: 'Local' }, () => {}), /Pretoria blanks/)
})

test('Huber trial keeps signed scans intact and rejects a changed reference', async () => {
  const run = await localFixture()
  const x = run.byId.get('ZAPR-0002').x
  x[1] = -15
  const model = await trainSite(run, { ...localSettings, screen: 'All eligible', loss: 'Huber', starts: '1' }, () => {})
  assert.equal(model.used.length, 13)
  assert.equal(x[1], -15)
  assert.ok(model.trials[0].objective > 0)
  await assert.rejects(readModel({ ...run, version: 'wrong' }, JSON.stringify(model)), /intact site model/)
})

test('follow weights returns to a custom limit, else to the weighting in use', () => {
  const on = followWeights(true, 'Custom', '', 1)
  assert.deepEqual(on, { rule: 'Own limit', kept: 'Custom' })
  assert.deepEqual(followWeights(false, on.rule, on.kept, 1), { rule: 'Custom', kept: '' })
  const plain = followWeights(true, 'Reference', '', 0)
  assert.deepEqual(followWeights(false, plain.rule, plain.kept, 1), { rule: 'Alternative', kept: '' })
  assert.deepEqual(followWeights(false, plain.rule, plain.kept, 0), { rule: 'Reference', kept: '' })
})
