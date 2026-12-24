import test from 'node:test'
import assert from 'node:assert/strict'
import { rowsOf, where, uniq, summarize, densities } from './table.ts'
import { nearestIndex, channelQuantiles, iqrRows, selectionBands, spectrumRanges, vipSquaredFractions, visibleShare } from './spectra.ts'
import { decodeRegions, encodeRegions, regionError } from './spectrumRegions.ts'
import { facetGrid, panelRow, panelLetter, fitColumns } from './facets.ts'

test('rowsOf accepts column and row tables', () => {
  const cols = { a: [1, 2], b: ['x', 'y'] }
  assert.deepEqual(rowsOf(cols), [{ a: 1, b: 'x' }, { a: 2, b: 'y' }])
  assert.deepEqual(rowsOf([{ a: 1 }]), [{ a: 1 }])
  assert.deepEqual(rowsOf(null), [])
})

test('where filters on values and value lists; uniq keeps first-seen order', () => {
  const rows = rowsOf({ g: ['b', 'a', 'b', 'c'], v: [1, 2, 3, 4] })
  assert.deepEqual(where(rows, { g: 'b' }).map((r) => r.v), [1, 3])
  assert.deepEqual(where(rows, { g: ['a', 'c'] }).map((r) => r.v), [2, 4])
  assert.deepEqual(uniq(rows, 'g'), ['b', 'a', 'c'])
})

test('summarize gives median and interval per group, skipping missing values', () => {
  const rows = rowsOf({ g: ['a', 'a', 'a', 'a', 'a', 'b'], v: [1, 2, 3, 4, null, 7] })
  const [a, b] = summarize(rows, ['g'], 'v')
  assert.equal(a.g, 'a'); assert.equal(a.mid, 2.5); assert.equal(a.lo, 1.75); assert.equal(a.hi, 3.25); assert.equal(a.n, 4)
  assert.equal(b.mid, 7); assert.equal(b.lo, 7)
  const [m] = summarize(rows, ['g'], 'v', { stat: 'mean', interval: 'minmax' })
  assert.equal(m.mid, 2.5); assert.equal(m.lo, 1); assert.equal(m.hi, 4)
})

test('densities share edges and each integrates to one', () => {
  const d = densities([{ key: 'a', values: [1, 10, 100] }, { key: 'b', values: [5, 5, 50, 500] }], { bins: 10, log: true })
  assert.equal(d.edges.length, 11)
  assert.ok(Math.abs(d.edges[0] - 1) < 1e-9 && Math.abs(d.edges[10] - 500) < 1e-6)
  const step = (Math.log10(500) - Math.log10(1)) / 10
  for (const s of d.series) assert.ok(Math.abs(s.density.reduce((a, c) => a + c, 0) * step - 1) < 1e-9)
  assert.equal(d.series[1].median, 27.5)
})

test('nearestIndex works on ascending and descending grids', () => {
  assert.equal(nearestIndex([500, 600, 700], 640), 1)
  assert.equal(nearestIndex([700, 600, 500], 640), 1)
  assert.equal(nearestIndex([700, 600, 500], 9999), 0)
  assert.equal(nearestIndex([700, 600, 500], -5), 2)
  assert.equal(nearestIndex([], 1), -1)
})

test('spectrum presets stay inside the measured grid, including native endpoints', () => {
  const corrected = spectrumRanges(4000, 1425)
  assert.deepEqual(corrected.find(r => r.key === 'ch'), { key: 'ch', label: 'C–H', high: 3000, low: 2800 })
  assert.equal(corrected.some(r => ['ptfe', 'common', 'below'].includes(r.key)), false)
  const native = spectrumRanges(3998.423, 500.124)
  assert.equal(native.find(r => r.key === 'high').high, 3998.423)
  assert.equal(native.find(r => r.key === 'below').low, 500.124)
  assert.ok(native.some(r => r.key === 'ptfe'))
  assert.deepEqual(spectrumRanges(2500, 2000).map(r => r.key), ['full'])
})

test('a chart’s own PTFE limits take precedence over the generic range', () => {
  const hump = spectrumRanges(1900, 550, [{ hi: 1250, lo: 1150, label: 'PTFE C–F' }])
  assert.deepEqual(hump.filter(r => r.label.includes('PTFE')), [
    { key: 'band-1250-1150', label: 'PTFE C–F', high: 1250, low: 1150, group: 'Marked bands' },
  ])
})

test('ignored channel presets follow the selected mask and the measured endpoints', () => {
  const mask = { key: 'oct1', co2_low: 1800, upper: 3600 }
  const ignored = (low, mask) => spectrumRanges(3993.923, low, selectionBands(mask), 'Ignored channels')
    .filter(r => r.group === 'Ignored channels').map(r => [r.high, r.low])
  assert.deepEqual(ignored(500.767, mask), [[3993.923, 3600], [2500, 1800], [1250, 1050], [600, 500.767]])
  assert.deepEqual(ignored(1426.447, mask), [[3993.923, 3600], [2500, 1800]])
  assert.deepEqual(ignored(500, { co2_low: 1850, upper: 3500 }), [[3993.923, 3500], [2500, 1850]])
  assert.deepEqual(ignored(500, { co2_low: null, upper: null }), [])
})

test('custom bands round-trip in links, clip to the source and reject invalid settings', () => {
  const r = { custom: true, label: 'C–H | α & β', hi: 2980.1, lo: 2810.4, visible: true, fill: '#fed123' }
  const settings = { regions: [r], builtins: false }
  assert.deepEqual(decodeRegions(encodeRegions(settings)), settings)
  const clipped = spectrumRanges(2900, 2000, [r])[1]
  assert.deepEqual([clipped.group, clipped.high, clipped.low], ['Custom regions', 2900, r.lo])
  assert.ok(!spectrumRanges(1900, 550, [r]).some(range => range.group === 'Custom regions'))
  assert.ok(regionError([r, { ...r, label: 'Duplicate' }]))
  assert.ok(regionError([r, { ...r, lo: 2800 }]))
  assert.ok(regionError([{ ...r, lo: r.hi }]))
  for (const bad of ['garbage', 'null', '[false,{}]', encodeRegions({ regions: [{ ...r, fill: 'url(#bad)' }], builtins: false }),
    encodeRegions({ regions: [{ ...r, hi: 4100 }], builtins: true })]) {
    assert.deepEqual(decodeRegions(bad), { regions: [], builtins: true })
  }
})

test('meeting VIP² shares use the full model and assign a boundary channel once', () => {
  const wn = [3000, 2900, 2800, 2700]
  const shares = vipSquaredFractions([2, 1, 0, 1])
  assert.ok(Math.abs(visibleShare(wn, shares, 3000, 2800) - 5 / 6) < 1e-12)
  assert.equal(visibleShare(wn, shares, 2800, 2700), 0)
  assert.equal(visibleShare(wn, shares, 1250, 1050), null)
  assert.equal(visibleShare(wn, vipSquaredFractions([0, 0, 0, 0]), 3000, 2800), null)
})

test('channelQuantiles and iqrRows', () => {
  const q = channelQuantiles([[1, 10], [2, 20], [3, NaN]], [0, 0.5, 1])
  assert.deepEqual(q, [[1, 10], [2, 15], [3, 20]])
  assert.deepEqual(iqrRows([[0], [1], [2], [3], [4]]), { lo: [1], mid: [2], hi: [3] })
  assert.deepEqual(iqrRows([[1], [2], [3]]), { lo: [1], mid: [2], hi: [3] })
  assert.throws(() => iqrRows([[1]]))
})

test('facetGrid fits columns to the width', () => {
  assert.deepEqual(facetGrid(1200, 8, { minCell: 260, maxCols: 4, gap: 16 }), { cols: 4, cell: 288, gap: 16 })
  assert.equal(facetGrid(600, 8).cols, 2)
  assert.equal(facetGrid(200, 3).cols, 1)
  assert.equal(facetGrid(2000, 2).cols, 2)
})

test('facetGrid caps a cell at maxCell', () => {
  assert.equal(facetGrid(1200, 2, { maxCell: 360 }).cell, 360)
})

test('panelRow puts panels side by side when their mins fit, else stacks them', () => {
  // a fixed square beside a growing sweep: the sweep takes the spare room
  assert.deepEqual(panelRow(1000, [{ min: 300, basis: 420, max: 420, grow: 0 }, { min: 260, basis: 360 }], 24), { stacked: false, widths: [420, 556] })
  // too narrow for both mins: stacked, each as wide as the container up to its max
  assert.deepEqual(panelRow(500, [{ min: 300, max: 420, grow: 0 }, { min: 260 }], 24), { stacked: true, widths: [420, 500] })
  // bases too wide: each shrinks toward its min in proportion to its slack
  const r = panelRow(700, [{ min: 300, basis: 500 }, { min: 300, basis: 500 }], 20)
  assert.equal(r.stacked, false)
  assert.deepEqual(r.widths, [340, 340])
  // spare room spills over once a panel reaches its max
  assert.deepEqual(panelRow(1000, [{ min: 200, basis: 200, max: 300 }, { min: 200, basis: 200 }], 0).widths, [300, 700])
  // one panel never counts as stacked
  assert.deepEqual(panelRow(400, [{ min: 240, max: 360 }]), { stacked: false, widths: [360] })
})

test('panelLetter runs a..z then aa', () => {
  assert.deepEqual([0, 1, 25, 26, 27].map(panelLetter), ['a', 'b', 'z', 'aa', 'ab'])
})

test('fitColumns puts boxes side by side when their text fits', () => {
  assert.equal(fitColumns(466, 190, 2), 2)   // two short readouts in a 466 px strip
  assert.equal(fitColumns(300, 190, 2), 1)   // too narrow: stacked
  assert.equal(fitColumns(1200, 190, 9), 4)  // many groups: rows of at most four
  assert.equal(fitColumns(1200, 190, 1), 1)
})
