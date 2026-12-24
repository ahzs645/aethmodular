import assert from 'node:assert/strict'
import { test } from 'node:test'
import { inGroup, leading } from './addisReplay.ts'

test('the leading factor, its margin over the second, and no leader without mass', () => {
  assert.deepEqual(leading([1, 0, 0, 3, 6]), { index: 4, second: 3, margin: .3 })
  assert.equal(leading([0, 0, 0, 0, 0]), null)
})

test('the changed switch narrows a group instead of replacing it', () => {
  const rows = [{ archived: [1], changed: true }, { archived: null, changed: true }, { archived: null, changed: false }, { archived: [1], changed: false }]
  const count = (group, changed) => rows.filter(r => inGroup(r, group, changed)).length
  assert.deepEqual(['All Addis', 'Additional', 'Archive matches'].map(g => [count(g, false), count(g, true)]), [[4, 2], [2, 1], [2, 1]])
})
