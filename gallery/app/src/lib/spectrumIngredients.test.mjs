import assert from 'node:assert/strict'
import fs from 'node:fs'
import test from 'node:test'
import zlib from 'node:zlib'
import { buildSpectra } from './everyFilter.ts'
import { patterns } from './fixedPmf.ts'
import { buildPublicRun } from './publicPmf.ts'
import { siteScans } from './publicScans.ts'
import { ingredients, nonNegative, takeApart } from './spectrumIngredients.ts'

const read = path => { const b = fs.readFileSync(new URL('../../public/data/' + path, import.meta.url)); return path.endsWith('.gz') ? zlib.gunzipSync(b) : b }
const json = path => JSON.parse(read(path)), buffer = b => b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength)
const site = json('spartan_network/index.json').sites.find(s => s.code === 'ETAD'), { rows } = json(site.filters)
const scans = siteScans(json(site.native), rows, buffer(read(site.scans)))
const data = buildSpectra(buildPublicRun(scans, json('pmf.json').rows), rows, scans, { first: '2023-01-01 00:00', IR: [] }, {})
const made = takeApart(data)
const at = w => data.wn.reduce((best, v, i) => Math.abs(v - w) < Math.abs(data.wn[best] - w) ? i : best, 0)

test('weights come back when the mixture allows them, and stop at zero when it does not', () => {
  const a = [1, 2, 3, 1], b = [0, 1, 1, 4], dot = (x, y) => x.reduce((s, v, i) => s + v * y[i], 0), gram = [[dot(a, a), dot(a, b)], [dot(b, a), dot(b, b)]]
  const fit = y => nonNegative(gram, [dot(a, y), dot(b, y)])
  fit(a.map((v, i) => 2 * v + 3 * b[i])).forEach((v, i) => assert(Math.abs(v - [2, 3][i]) < 1e-9))
  const [x, y] = fit(a.map((v, i) => 2 * v - .1 * b[i]))
  assert(x > 0 && y === 0)
})

test('chemistry alone gives shapes with the bands of the substances', () => {
  assert.equal(made.filters.length, 228)
  const shape = k => made.shapes[ingredients.findIndex(d => d.key === k)], peak = k => data.wn[shape(k).indexOf(Math.max(...shape(k)))]
  assert(peak('Sulfate') > 3150 && peak('Sulfate') < 3250, 'N-H of ammonium')
  assert.equal(shape('Sulfate')[at(3500)], 0)
  assert(shape('Dust')[at(3618)] > shape('Dust')[at(3650)], 'O-H of clay')
  assert(Math.abs(peak('Rest') - 2920) < 12, 'C-H')
})

test('the factors split as the Python version says', () => {
  const share = (p, k) => Math.round(100 * made.factors[patterns.indexOf(p)][ingredients.findIndex(d => d.key === k)])
  // 5 to 95 % range over 80 random draws of months
  for (const [p, k, lo, hi] of [['Fossil Fuel Combustion', 'Sulfate', 89, 94], ['Sea Salt Mixed', 'Dust', 57, 88], ['Wood Burning', 'Potassium', 17, 29], ['Wood Burning', 'Rest', 61, 75],
    ['Charcoal', 'Black carbon', 12, 38], ['Polluted Marine', 'Sulfate', 42, 70]]) assert(share(p, k) >= lo && share(p, k) <= hi, p + ' ' + k + ' ' + share(p, k))
  made.factors.forEach(f => assert(Math.abs(f.reduce((a, b) => a + b, 0) - 1) < 1e-9))
})

test('the exported gypsum band is what the published scans hold', () => {
  const file = JSON.parse(fs.readFileSync(new URL('./gypsum.json', import.meta.url))), addis = file.sites.find(s => s.code === 'ETAD')
  const band = s => {
    const step = (s.last - s.first) / (s.total - 1), y = w => { const at = (w - s.first) / step, k = Math.floor(at); return s.y[k] + (at - k) * (s.y[k + 1] - s.y[k]) }
    const mean = c => Array.from({ length: 9 }, (_, i) => y(c - 4 + i)).reduce((a, b) => a + b, 0) / 9
    return 1e4 * (mean(3544) - (mean(3516) + mean(3572)) / 2)
  }
  const mine = new Map(scans.filter(s => s.y && s.status === 'eligible').map(s => [s.id.split('-').slice(0, 2).join('-'), band(s)])), gaps = addis.id.flatMap((id, i) => mine.has(id) ? [mine.get(id) - addis.height[i]] : [])
  assert(gaps.length > 240)
  // one shift for every filter: the mean of the network's blanks
  assert(Math.max(...gaps) - Math.min(...gaps) < .02, String([Math.min(...gaps), Math.max(...gaps)]))
  assert.equal(file.sites.length, 28)
})

test('band scores: dust and ammonium are read from their own bands, shuffled species are not', () => {
  const { species, windows } = JSON.parse(fs.readFileSync(new URL('./bandSkill.json', import.meta.url))), of = f => species.find(s => s.field === f).beyond
  const at = (f, w) => of(f).windows[windows.findIndex((lo, i) => w >= lo && w < windows[i + 1])]
  assert(at('Silicon', 3690) > .8 && at('Ammonium', 3100) > .8 && of('Copper').whole < .05)
  species.forEach(s => { assert.equal(s.beyond.windows.length, windows.length - 1); assert(Math.abs(s.shuffled) < .1) })
})
