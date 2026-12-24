import { test } from 'node:test'
import assert from 'node:assert/strict'
import { auditFits, bandErrors, fixedFields, identifyRun, profileArea, projectPack, qualityLimit, within } from './fixedPmf.ts'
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
