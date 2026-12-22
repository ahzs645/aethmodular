import assert from 'node:assert/strict'
import test from 'node:test'
import { comparableUnits } from './axes.ts'
import { fitAxisTitle } from './axisTitle.ts'
import { PAGE_SERIES, seriesOf } from './pageSeries.ts'
import { textWidth } from './fitLabel.ts'

test('a pair is a method comparison when its units match, or are mass against absorption', () => {
  assert.ok(comparableUnits('µg/m³', 'ug/m3'))
  assert.ok(comparableUnits('µg/m³', 'Mm⁻¹') && comparableUnits('Mm⁻¹', 'µg/m³'))
  assert.ok(!comparableUnits('°C', 'µg/m³') && !comparableUnits('%', 'Mm⁻¹'))
})

test('an axis title keeps one line where it fits, takes two where it does not, and is cut after that', () => {
  assert.deepEqual(fitAxisTitle('FTIR EC (µg/m³)', 300), { text: 'FTIR EC (µg/m³)', wrap: false })
  const long = 'HIPS Fabs / MAC 10, linearised with the ceiling 2.26 (µg/m³)'
  assert.deepEqual(fitAxisTitle(long, 260), { text: long, wrap: true })
  const cut = fitAxisTitle(`${long} and a second clause nobody could read on a phone`, 160)
  assert.ok(cut.wrap && cut.text.endsWith('…') && textWidth(cut.text, 12, 600) < 2 * 170)
  assert.deepEqual(fitAxisTitle(undefined, 100), { text: undefined, wrap: false })
})

test('a page belongs to one series, as its main page, a dated record or a study', () => {
  for (const s of PAGE_SERIES) {
    assert.equal(seriesOf(s.main.tab, s.main.page)?.role, 'main')
    for (const r of s.records) assert.equal(seriesOf(r.tab, r.page)?.role, 'record')
    const keys = [s.main, ...s.records, ...s.studies].map((p) => `${p.tab}:${p.page}`)
    assert.equal(new Set(keys).size, keys.length)
  }
  assert.equal(seriesOf('correlation'), null)
})
