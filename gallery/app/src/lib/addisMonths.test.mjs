import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import test from 'node:test'
import { addisMonthFilters, addisMonths } from './addisMonths.ts'

const smoke = JSON.parse(readFileSync(new URL('./woodSmoke.json', import.meta.url)))

test('the Addis lignin row is the one in woodSmoke.json', () => {
  const addis = smoke.sites.find(s => s.site === 'ETAD')
  assert.deepEqual(addisMonths.find(r => r.key === 'lignin').values, addis.months.map(m => m.height))
  assert.deepEqual(addisMonthFilters, addis.months.map(m => m.n))
  assert(addisMonths.every(r => r.values.length === 12))
})
