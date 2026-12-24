import { test } from 'node:test'
import assert from 'node:assert/strict'
import { samplingInventory } from './availability.ts'
import { fieldSummary, matchedFilters, siteCards, sortCards } from './siteCards.ts'
import { hipsScopeIds, viewRows } from './viewFields.ts'

test('sampling uses the release date, preserves the boundary and leaves undated sites out of both periods', () => {
  const result = samplingInventory(['2026-08-07', '2024-08-07', '2024-08-06', '', '—', '2030-02-31']
    .map((date_max, code) => ({ code, date_max })))
  assert.equal(result.cutoff, '2024-08-07')
  assert.equal(result.groups.All.size, 6)
  assert.deepEqual([...result.groups.Recent], [0, 1])
  assert.deepEqual([...result.groups.Earlier], [2])
  assert.deepEqual([...result.groups.Undated], [3, 4, 5])
  assert.equal(samplingInventory([]).newest, '')
})

const row = (id, code, x, date = '2024-01-02') => ({ id, code, site: 'Same city', date, x })

test('the carbon comparison matches by physical ID and effective EC, including only finite corrected values at the cut', () => {
  const sample = (id, tau) => ({ ...row(id, 'S'), 'PM2.5 mass': 10, 'EC (FTIR)': 0,
    'HIPS BC': tau / 10, 'Sampled volume': 353, 'HIPS Fabs': tau })
  const raw = [sample('light', 0.2), sample('cut', 0.5), sample('cut', 0.5), sample('ceiling', 2),
    { ...sample('no EC', 0.7), 'EC (FTIR)': null, variant: 3 },
    { ...sample('no PM', 0.7), 'PM2.5 mass': NaN },
    { ...sample('no volume', 0.7), 'Sampled volume': null },
    { ...sample('public', 0.6), 'HIPS Fabs': null, 'HIPS BC': null, 'BC (public HIPS)': 2, 'BC (public SSR estimate)': 3 }]
  const options = { mac: 10, exportMac: 10, ratios: [], basis: 'conc', units: {}, hipsCeiling: 2, hipsScope: 'past', hipsCut: 0.5 }
  const shown = viewRows(raw, options)
  const ids = hipsScopeIds(raw, options)
  assert.deepEqual(matchedFilters(shown, 'EC (FTIR)').map(r => r.id), ['light', 'cut'])
  assert.deepEqual(matchedFilters(shown, 'EC (FTIR)', ids).map(r => r.id), ['cut'])
  assert.deepEqual(matchedFilters(shown, 'variant', ids).map(r => r.id), ['no EC'])
  assert.deepEqual(matchedFilters(shown, 'EC (FTIR)', new Set()), [])
})

const rows = [row('a', 'A', 0), row('a', 'A', 0), row('b', 'A', 2), row('c', 'A', 4, '2023-12-03'),
  row('d', 'A', null), row('e', 'B', 10), row('f', 'C', Infinity)]

test('card medians, monthly trends, coverage and the pooled summary count physical IDs once and keep zero', () => {
  const cards = siteCards(rows, rows, ['x'])
  assert.equal(cards.length, 3)
  assert.equal(cards[0].n, 4)
  assert.equal(cards[0].from, '2023-12-03')
  const stat = cards[0].stats[0]
  assert.equal(stat.summary.median, 2)
  assert.equal(stat.summary.n, 3)
  assert.deepEqual(stat.spark.map(point => point.v), [4, 1])
  assert.equal(cards[2].stats[0].summary, null)
  const { summary, contributors } = fieldSummary(rows, 'x')
  assert.equal(summary.median, 3)
  assert.equal(summary.mean, 4)
  assert.deepEqual(contributors.map(r => r.id), ['a', 'b', 'c', 'e'])
  assert.deepEqual(sortCards(cards, 'First field ↓').map(c => c.code), ['B', 'A', 'C'])
  assert.deepEqual(sortCards(cards, 'Filters ↓').map(c => c.n), [4, 1, 1])
  assert.deepEqual(siteCards([], rows, ['x']), [])
})

test('a documented alternative keeps its method and contributors, without filling gaps in an existing series', () => {
  const old = { ...row('a', 'A'), 'BC (public SSR estimate)': 3 }
  const newer = { ...row('b', 'A'), 'HIPS BC': 4 }
  const alt = siteCards([old], [old], ['HIPS BC'])[0].stats[0]
  assert.equal(alt.field, 'BC (public SSR estimate)')
  assert.equal(alt.equivalent.for, 'HIPS BC')
  assert.deepEqual(alt.contributors, [old])
  const gap = siteCards([old], [old, newer], ['HIPS BC'])[0].stats[0]
  assert.equal(gap.summary, null)
  assert.equal(gap.missing.inSelection, true)
  assert.equal(fieldSummary([old, newer], 'HIPS BC').summary.n, 1)
})

test('only finite HIPS contributors in each card and map field count toward linearisation', () => {
  const filters = [
    { ...row('a', 'A'), 'HIPS BC': 3, 'BC (public HIPS)': 3 },
    { ...row('b', 'A'), 'HIPS BC': 1 },
    { ...row('c', 'A'), 'HIPS BC': null },
    { ...row('d', 'B'), 'BC (public SSR estimate)': 5 },
    { ...row('e', 'C'), 'BC (public HIPS)': 2 },
  ]
  const applies = new Set(['a', 'c', 'e'])
  const cards = siteCards(filters, filters, ['HIPS BC'], applies)
  assert.deepEqual(cards.map(c => c.stats[0].linearised), [1, null, 1])
  assert.equal(fieldSummary(filters, 'HIPS BC', applies).linearised, 1)
  assert.equal(fieldSummary(filters, 'BC (public HIPS)', applies).linearised, 2)
  assert.equal(fieldSummary(filters, 'HIPS BC').linearised, null)
})
