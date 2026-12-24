import { test } from 'node:test'
import assert from 'node:assert/strict'
import { fixedFields, projectPack, within } from './fixedPmf.ts'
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
