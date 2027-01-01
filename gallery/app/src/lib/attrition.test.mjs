import assert from 'node:assert/strict'
import { test } from 'node:test'
import { attrition } from './attrition.ts'

const rows = Array.from({ length: 12 }, (_, i) => ({ id: `F${i}`, even: i % 2 === 0, small: i < 5 }))
const start = { key: 'all', label: 'all' }

test('a row is lost once, at the first cut it fails, and nothing goes missing', () => {
  const steps = attrition(rows, [{ key: 'e', label: 'even', keep: (r) => r.even }, { key: 's', label: 'small', keep: (r) => r.small }], start)
  assert.deepEqual(steps.map((s) => [s.key, s.kept.length, s.lost.length]), [['all', 12, 0], ['e', 6, 6], ['s', 3, 3]])
  const last = steps.at(-1).kept
  assert.equal(last.length + steps.reduce((n, s) => n + s.lost.length, 0), rows.length)
  assert.deepEqual(last, rows.filter((r) => r.even && r.small))
})

test('a cut that removes nothing is left out unless it is always listed', () => {
  const all = { keep: () => true }
  assert.deepEqual(attrition(rows, [{ key: 'a', label: 'a', ...all }, { key: 'b', label: 'b', always: true, ...all }], start).map((s) => s.key), ['all', 'b'])
  assert.deepEqual(attrition([], [{ key: 'a', label: 'a', ...all }], start).map((s) => s.kept.length), [0])
})
