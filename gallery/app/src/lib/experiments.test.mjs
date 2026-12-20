import test from 'node:test'
import assert from 'node:assert/strict'
import { agreement } from './stats.ts'
import { EXPERIMENTS } from './experiments.ts'
import { closeoutReview } from './closeoutReview.ts'

test('seasonal comparison separates an additive offset from strength of association', () => {
  const points = [1, 2, 3].map(x => ({ x, y: x + 5 }))
  assert.deepEqual(agreement([...points, { x: NaN, y: 0 }]), { n: 3, rms: 5, r2: 1 })
  assert.deepEqual(agreement([]), { n: 0, rms: null, r2: null })
  assert.deepEqual(agreement([{ x: 1, y: 1 }]), { n: 1, rms: 0, r2: null })
  assert.equal(agreement(points.map(p => ({ ...p, y: 0 }))).r2, null)
})

test('the closeout and the six-figure export use the same figures, in order, with the same controls', () => {
  const study = EXPERIMENTS.find(s => s.key === 'closeout')
  const review = closeoutReview('2026-11-07', 'verified', true)
  assert.deepEqual(study.steps.map(s => [s.id, s.query]), review.items.map(i => [i.chart, i.view.q]))
})

test('each guide step has a unique chart destination within its guide', () => {
  assert.equal(new Set(EXPERIMENTS.map(s => s.key)).size, EXPERIMENTS.length)
  for (const study of EXPERIMENTS) {
    assert.ok(study.steps.length > 1)
    assert.equal(new Set(study.steps.map(s => s.id)).size, study.steps.length, study.key)
    for (const step of study.steps) assert.ok(step.id && step.tab && step.label)
  }
})
