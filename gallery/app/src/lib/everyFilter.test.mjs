import assert from 'node:assert/strict'
import fs from 'node:fs'
import test from 'node:test'
import zlib from 'node:zlib'
import { polygonHull } from 'd3'
import { binning, buildSpectra, during, ends, flatMap, level, meanDay, ordered, orders, sootOf, tie } from './everyFilter.ts'
import { patterns } from './fixedPmf.ts'
import { buildPublicRun } from './publicPmf.ts'
import { siteScans } from './publicScans.ts'

const read = path => { const b = fs.readFileSync(new URL('../../public/data/' + path, import.meta.url)); return path.endsWith('.gz') ? zlib.gunzipSync(b) : b }
const json = path => JSON.parse(read(path)), buffer = b => b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength)
const site = json('spartan_network/index.json').sites.find(s => s.code === 'ETAD'), { rows } = json(site.filters)
const scans = siteScans(json(site.native), rows, buffer(read(site.scans)))
const starts = Object.fromEntries(Object.entries(json('weather/filters/ETAD.json').windows).map(([id, w]) => [id, w[0]]))
const data = buildSpectra(buildPublicRun(scans, json('pmf.json').rows), rows, scans, json('aethalometer/overview/hourly/ETAD.json'), starts)
const map = flatMap(data.filters.map(f => f.shape)), alike = f => map.place(f.shape).x
map.turn(data.factors[1], data.factors[0])

test('bins never cross a gap, and a levelled mixture lies between its parts', () => {
  assert.deepEqual(binning([1, 2, 3, 50, 51], 2), [[0, 1], [2], [3, 4]])
  const bins = [[0], [1], [2]], a = level([1, 2, 3], bins), b = level([6, 3, 0], bins), mix = level([7, 5, 3], bins)
  const share = 6 / 15
  mix.forEach((v, i) => assert(Math.abs(v - (share * a[i] + (1 - share) * b[i])) < 1e-12))
})

test('every public Addis filter is there, with lignin as the exporter reads it', () => {
  assert.equal(data.filters.length, 245)
  assert(data.wn[data.cut] - data.wn[data.cut - 1] > 150)
  const mine = data.filters.map(f => f.lignin).sort((a, b) => a - b), theirs = JSON.parse(fs.readFileSync(new URL('./smokeStory.json', import.meta.url))).night.lignin.all
  assert.equal(mine.length, theirs.length)
  mine.forEach((v, i) => assert(Math.abs(v - theirs[i]) < .02, i + ': ' + v + ' ' + theirs[i]))
  assert.equal(data.filters.reduce((a, f) => f.lignin > a.lignin ? f : a).date, '2023-09-27')
})

test('the map keeps nine tenths of the differences, and Charcoal lies inside the other factors', () => {
  assert(map.kept[0] + map.kept[1] > .88 && map.kept[0] > map.kept[1])
  const at = data.factors.map(s => { const p = map.place(s); return [p.x, p.y] })
  assert(at[1][0] > 0 && at[0][1] > 0)
  assert.equal(polygonHull(at).some(p => p === at[patterns.indexOf('Charcoal')]), false)
})

test('orders are ascending, and the two ends do not overlap', () => {
  for (const order of orders) {
    const list = ordered(data.filters, order, alike), [low, high] = ends(list, order)
    list.forEach((d, i) => assert(!i || d.v >= list[i - 1].v))
    assert(low.filters.length > 20 && !low.filters.some(f => high.filters.includes(f)))
  }
})

test('soot is read by clock hour from 09:00', () => {
  const hourly = { first: '2023-01-01 00:00', IR: Array.from({ length: 72 }, (_, i) => 1000 * i) }
  assert.deepEqual(sootOf('2023-01-01 09:00', hourly).slice(0, 2), [9, 10])
  const early = sootOf('2023-01-01 07:15', hourly)
  assert.equal(early[0], 9); assert.equal(early[22], 7); assert.equal(early[23], 8)
  assert.equal(sootOf('2023-01-03 20:00', hourly), null)
})

test('evening soot grows with the Charcoal share and hardly with Wood Burning', () => {
  const ratio = (order, hours) => { const [a, b] = ends(ordered(data.filters.filter(f => f.soot), order, alike), order).map(g => meanDay(g.filters)); return during(b, hours) / during(a, hours) }
  const evening = [18, 19, 20, 21, 22, 23]
  assert(ratio('Charcoal', evening) > 2.3 && ratio('Charcoal', [6, 7, 8]) < 1.7)
  assert(ratio('Wood Burning', evening) < 1.4 && ratio('Lignin peak', evening) > 1.8)
})

test('a tie is a rank correlation, and a shared season alone makes none within months', () => {
  const pairs = Array.from({ length: 90 }, (_, i) => { const m = i % 3; return { a: 100 * m + (i * 7) % 30, b: 100 * m + (i * 11) % 30, month: String(m) } })
  assert(tie(pairs, false).r > .85); assert(Math.abs(tie(pairs, true).r) < .35)
  assert.equal(tie(pairs.slice(0, 20), false), null)
})
