import assert from 'node:assert/strict'
import { test } from 'node:test'
import { soloIn } from './legendSolo.ts'

const peers = ['A', 'B', 'C']
const toggle = (h, l) => { const n = new Set(h); if (!n.delete(l)) n.add(l); return n }
/** what a double-click does: the first click toggles, the second solos */
const double = (h, l) => [...soloIn(toggle(h, l), l, peers)].sort()

test('a double-click leaves one item on, whatever was hidden before', () => {
  assert.deepEqual(double(new Set(), 'A'), ['B', 'C'])
  assert.deepEqual(double(new Set(['A']), 'A'), ['B', 'C'])
  assert.deepEqual(double(new Set(['B']), 'A'), ['B', 'C'])
  assert.deepEqual(double(new Set(peers), 'A'), ['B', 'C'])
})
test('a double-click on the item already alone shows every item again', () => {
  assert.deepEqual(double(new Set(['B', 'C']), 'A'), [])
})
test('entries that are not peers keep their state, and a lone item is never left hidden', () => {
  assert.deepEqual([...soloIn(new Set(['A', 'overlay']), 'A', peers)].sort(), ['B', 'C', 'overlay'])
  assert.deepEqual([...soloIn(new Set(['A']), 'A', ['A'])], [])
})
