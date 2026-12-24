import assert from 'node:assert/strict'
import { test } from 'node:test'
import { alignShapes, compareShapes, snapshots } from './pmfCompare.ts'

test('matching maximizes the total cosine, preserves the original numbering and uses each factor once', () => {
  const a = [[1, 0], [0, 1]], b = [[0, 4], [3, 0]]
  assert.deepEqual(alignShapes(a, b), [{ index: 1, cosine: 1 }, { index: 0, cosine: 1 }])
  const rank7 = Array.from({ length: 7 }, (_, i) => Array.from({ length: 7 }, (_, j) => Number(i === j)))
  assert.deepEqual(alignShapes(rank7, rank7.slice().reverse()).map(m => m.index), [6, 5, 4, 3, 2, 1, 0])
  const tricky = alignShapes([[1, 1], [1, 0]], [[1, 0], [0, 1]])
  assert.deepEqual(tricky.map(m => m.index), [1, 0])
})

test('tracking uses only the selected dates, retains missing fits and follows a factor through a swap', () => {
  const left = { profiles: [[0, 1], [1, 0]] }, right = { profiles: [[1, 0], [0, 1]] }
  const periods = ['a', 'b', 'c'].map(first => ({ first, train: [12, 16] }))
  const frames = snapshots({ sites: ['A', 'B'], periods }, { fits: [
    { source: 'A', tests: ['a', 'b'], library: left }, { source: 'A', tests: ['c'], library: right },
    { source: 'B', tests: ['b', 'c'], library: right }, { source: 'A_B', tests: ['a'], library: right },
  ] }, 0, 1)
  const comparison = compareShapes(frames, 'both', 0)
  assert.equal(comparison[0].factors[0].cosine, null)
  assert.equal(comparison[1].factors[0].right, 1)
  assert.equal(comparison[2].factors[0].left, 1)
  const history = compareShapes(frames, 'left', 0)
  assert.equal(history[2].factors[0].right, 1)
  assert.equal(history[2].factors[0].cosine, 1)
  const missing = compareShapes(frames.map(s => ({ ...s, left: undefined })), 'left', 0)
  assert.ok(missing.every(s => !s.factors.length))
})
