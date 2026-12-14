// Freeze the article's reported statistics alongside its text, like lib/hipsSites.json.
// This is a manuscript revision, not a live gallery export. Run only to update that revision:
// node scripts/import-hips-paper.mjs /path/to/HIPS-analysis/tables   (Node 24)
import { readFileSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import assert from 'node:assert/strict'
import { csvParse } from 'd3'
import { CENTRAL_CEILING, DEFAULT_PAST_TAU, linearise } from '../src/lib/hipsLinearise.ts'
import { networkFilters } from '../src/lib/hipsRules.ts'
import { quantile } from '../src/lib/stats.ts'

const read = name => csvParse(readFileSync(join(process.argv[2], name + '.csv'), 'utf8'))
const round = n => +Number(n).toFixed(8)
const p = CENTRAL_CEILING, c = DEFAULT_PAST_TAU
const data = JSON.parse(readFileSync('public/data/spartan_reference.json', 'utf8'))
const direct = networkFilters(data.rows.filter(r => r['HIPS Fabs'] > 0))
const sites = { ETAD: 'Addis Ababa', INDH: 'Delhi', BDDU: 'Dhaka', BIBU: 'Bujumbura', IDBD: 'Bandung', INJA: 'Jaipur' }
const settings = [1.9, p, 2.6]
const trial = Object.entries(sites).map(([code, name]) => {
  const sample = direct.filter(r => r.code === code)
  const s = read('volumes').find(r => r.set === 'direct' && r.code === code)
  assert.equal(sample.length, +s.n)
  assert.equal(sample.filter(r => r.tau > c).length, +s.over45)
  const scenarios = settings.map((ceiling, j) => {
    const rate = sample.map(r => linearise(r.tau, ceiling) / r.volume)
    const threshold = linearise(c, ceiling)
    const q90 = quantile(rate, .9)
    assert.ok(Math.abs(threshold / q90 - +s[['V19', 'V226', 'V26'][j]]) < 1e-7)
    // One count for each 0.05 m³ from 0.50 through 8.00. No filter data leave the importer.
    const counts = Array.from({ length: 151 }, (_, i) => rate.filter(r => r * ((10 + i) / 20) > threshold).length)
    return { ceiling, q90: round(q90), counts }
  })
  return { code, name, n: +s.n, above: +s.over45, shortcut: round(s.draftV), linear: round(s.linearV), scenarios }
})
const medians = read('improve_strata').map(r => ({ m: round(r.M), tau: round(r.t), n: +r.n }))
assert.equal(medians.reduce((n, r) => n + r.n, 0), 347936)
const folds = read('site_folds')
const fits = read('shape_comparison').filter(r => ['hyper', 'linear', 'gamma'].includes(r.form)).map(r => {
  function score(subset) {
    const test = folds.filter(s => s.form === r.form && s.subset === subset)
    assert.equal(test.length, 10)
    return round(test.reduce((x, f) => x + f.n * f.MALE, 0) / test.reduce((n, f) => n + +f.n, 0))
  }
  return { id: r.form, a: round(r.a), shape: round(r.parameter), all: score('all'), heavy: score('mass ≥20') }
})
const loss = Object.fromEntries(['prev','neigh','M','tau','csn'].map(k => {
  const points = k === 'csn' ? read('csn_curve') : read('onset_curves').filter(r => r.grouping === k)
  const s = read('onset_summary').find(r => r.order === k && r.metric === 'loss45')
  return [k, { lo: round(s.lo90), hi: round(s.hi90), at45: round(s.estimate), points: points.map(r => ({ x: round(r.tau ?? r.t), y: round(100 * r.loss) })) }]
}))
const periods = read('period_loss').slice(0, 6).map(r => ({ group: r.sample, start: +r.from, sites: +r.sites, n: +r.n, loss: round(r.loss45_pct) }))
const paired = read('period_boot').slice(1).filter(r => r.change_pp).map(r => +r.change_pp)
const contrast = { n: paired.length, lo: round(quantile(paired, .05)), hi: round(quantile(paired, .95)) }
const pooled = read('seasonal').filter(r => !r.group.startsWith('1/p')).map(r => ({
  start: +r.start, group: r.group.replace('-', '–'), n: +r.n, v: round(r.estimate), lo: round(r.lo90), hi: round(r.hi90),
}))
const seasonal = read('matched_seasons').map(r => ({ start: +r.start, mass: r.lo_mass + '–' + r.hi_mass, sites: +r.sites, value: round(r.change_pct), lo: round(r.lo90), hi: round(r.hi90) }))
const monitors = read('slopes').filter(r => ['HIPS', 'FTIR', 'full'].includes(r.model)).map(r =>
  ({ site: r.site, model: r.model, n: +r.filters, v: round(r.slope), lo: round(r.lo90), hi: round(r.hi90) }))
const uv = read('uv_check').filter(r => r.sample === 'all' && ['HIPS','OD650','b650 x V'].includes(r.outcome)).map(r =>
  ({ model: r.outcome, n: +r.n, v: round(r.exponent), lo: round(r.lo90), hi: round(r.hi90) }))
const scores = read('scores').filter(r => ['expanded','direct'].includes(r.set) && +r.cut === c && +r.p === p)
  .map(r => ({ sample: r.set, sites: +r.sites, n: +r.n, rule: r.rule, value: round(r.med_dist), closer: +r.closer, further: +r.further }))
const transfer = read('addis_transfer').filter(r => r.reference === 'raw').map(r =>
  ({ model: r.model, error: round(r.median), diff: round(r.difference), lo: round(r.lo95), hi: round(r.hi95) }))
const summary = { medians, fits, loss, periods, contrast, pooled, seasonal, monitors, uv, scores, transfer, trial }
writeFileSync('src/lib/hipsPaperData.json', JSON.stringify(summary, null, 2) + '\n')
