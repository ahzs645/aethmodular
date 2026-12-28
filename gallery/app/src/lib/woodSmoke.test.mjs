import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import test from 'node:test'
import { scaled, showsWood } from './woodSmoke.ts'

const smoke = JSON.parse(readFileSync(new URL('./woodSmoke.json', import.meta.url)))

test('fresh wood smoke stays above, and coal smoke at or below, the limit that outlines a cell', () => {
  for (const l of smoke.lab) if (l.label === 'Fresh wood smoke') assert(l.lo > smoke.limit); else if (l.label.includes('coal')) assert(l.hi <= smoke.limit)
  assert(smoke.lab.some(l => l.hi === smoke.limit))
})

test('wood smoke shows at three sites over the year and at no month elsewhere', () => {
  const shown = smoke.sites.filter(s => showsWood(s.year, smoke.limit)).map(s => s.site)
  assert.deepEqual(shown, ['CLTA', 'BIBU', 'ETAD'])
  for (const s of smoke.sites) if (!shown.includes(s.site)) assert(!s.months.some(m => showsWood(m, smoke.limit)), s.site)
  assert(!showsWood(null, smoke.limit))
})

test('every published group is an aggregate, and its range holds its value', () => {
  for (const s of smoke.sites) for (const g of [s.year, ...s.months]) if (g) {
    assert(g.n >= 4 && g.shape.length === smoke.grid.length)
    if (g.share !== null) assert(g.lo <= g.share && g.share <= g.hi)
  }
})

test('scaling puts the top of the band at one', () => assert.equal(Math.max(...scaled([1, 4, 2], [1530, 1515, 1505])), 1))
