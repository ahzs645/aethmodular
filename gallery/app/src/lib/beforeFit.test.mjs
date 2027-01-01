import assert from 'node:assert/strict'
import test from 'node:test'
import { exclusionReason, isHandReason } from './exclusionMode.ts'
import { beforeFit, groupedRegressions, putBack } from './siteRegression.ts'

const state = { mode: 'mark', inclIds: new Set(), dropIds: new Set(['A-1', 'A-2', 'A-3']), dropWhy: { 'A-2': 'torn' } }
const hand = (row) => isHandReason(exclusionReason(row, state))

test('only the reader’s own exclusions are compared, never the export’s', () => {
  assert.equal(hand({ id: 'A-1' }), true)
  assert.equal(hand({ id: 'A-2' }), true, 'with a reason')
  assert.equal(hand({ id: 'A-3', excluded: true, exclusion_reason: 'contaminated' }), false, 'out on both counts')
  assert.equal(hand({ id: 'A-4', excluded: true, exclusion_reason: '' }), false)
  assert.equal(hand({ id: 'A-5' }), false, 'counted')
})

const access = { x: (p) => p.x, y: (p) => p.y, site: (p) => p.site, color: () => '#000', options: () => ({}) }
const line = (site, slope, n) => Array.from({ length: n }, (_, i) => ({ site, x: i, y: slope * i }))

test('a fit is set beside its own before, and a site that lost nothing has none', () => {
  const now = [...line('a', 2, 5), ...line('b', 1, 5)], back = [...now, { site: 'a', x: 10, y: 50 }]
  const groups = putBack(groupedRegressions(now, 'site', access), groupedRegressions(back, 'site', access))
  const [a, b] = ['a', 'b'].map((n) => groups.find((g) => g.name === n))
  assert.equal(a.stats.slope, 2)
  assert.equal(a.stats.n, 5, 'the fit itself is untouched')
  assert.equal(a.before.n, 1)
  assert.ok(a.before.stats.slope > 3)
  assert.equal(b.before, null)
  assert.equal(beforeFit(null, a.stats), null)
  assert.equal(beforeFit(a.stats, null), null)
})
