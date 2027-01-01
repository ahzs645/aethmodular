import assert from 'node:assert/strict'
import test from 'node:test'
import { nextStep, walkTo } from './playback.ts'

test('steps run in order and start again after the last', () => {
  assert.equal(nextStep([1, 3, 4], null), 1)
  assert.equal(nextStep([1, 3, 4], 1), 3)
  assert.equal(nextStep([1, 3, 4], 4), 1)
  assert.equal(nextStep([], null), null)
})

test('a walked path keeps its number of points and says when it has no value for the step', () => {
  const pts = [{ key: 2 }, { key: 3 }, { key: 6 }]
  assert.equal(walkTo(pts, 1), null)
  assert.deepEqual(walkTo(pts, 3), { trail: [pts[0], pts[1], pts[1]], head: pts[1], here: true })
  assert.deepEqual(walkTo(pts, 5), { trail: [pts[0], pts[1], pts[1]], head: pts[1], here: false })
})
