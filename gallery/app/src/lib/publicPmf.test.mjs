/**
 * The Addis PMF rebuilt from public scans gives the results of the private study.
 * The numbers are the study's own: steps, misfits and set counts from its three selected fits.
 */
import assert from 'node:assert/strict'
import fs from 'node:fs'
import test from 'node:test'
import zlib from 'node:zlib'
import { addisProjections, readReplay } from './addisReplay.ts'
import { assembleReplay, buildPublicRun, buildPublicSite, recipes, refitTasks } from './publicPmf.ts'
import { decodeTrace } from './spartan.ts'
import { fitFive } from './pmf5/solver.ts'
import { quantile } from './stats.ts'
import { randomDoubles } from './pmf5/start.ts'
import { readPack, siteScans } from './publicScans.ts'

const data = path => new URL('../../public/data/' + path, import.meta.url)
const read = path => { const b = fs.readFileSync(data(path)); return path.endsWith('.gz') ? zlib.gunzipSync(b) : b }
const json = path => JSON.parse(read(path))
const buffer = b => b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength)

test('starts are numpy\'s, draw for draw', () => {
  // numpy.random.default_rng(seed).random(3)
  const expected = { 1: [0.5118216247002567, 0.9504636963259353, 0.14415961271963373], 10: [0.9560017096289753, 0.20768181007914688, 0.8284448852745308] }
  for (const [seed, values] of Object.entries(expected)) {
    const next = randomDoubles(Number(seed))
    assert.deepEqual(values.map(() => next()), values)
  }
})

test('public scans and the published amounts reproduce the study', { timeout: 240_000 }, async () => {
  const site = json('spartan_network/index.json').sites.find(s => s.code === 'ETAD')
  const published = json('pmf.json').rows
  const run = buildPublicRun(siteScans(json(site.native), json(site.filters).rows, buffer(read(site.scans))), published)
  assert.equal(run.grid.length, 1591)
  assert.deepEqual(run.inventory, { eligible: 245, excluded: 8, blank: 37, held: 6 })
  assert.equal([...run.byId.values()].filter(s => s.ref).length, 101)
  assert.deepEqual(run.weights.map(w => +(100 * w.limit).toFixed(2)), [9.85, 10.4])

  const wasm = fs.readFileSync(new URL('./pmf5/pmf5.wasm', import.meta.url))
  const fits = await Promise.all(refitTasks(run, published).map(task => fitFive(wasm, task)))
  assert.ok(fits.every(f => f.converged))
  assert.deepEqual(fits.map(f => f.steps), [1380, 830, 1670])
  const replay = readReplay({ ...run, replay: JSON.stringify(assembleReplay(run, published, fits)) })
  assert.deepEqual(replay.fits.map(f => +(100 * f.misfit).toFixed(2)), [9.86, 12.08, 13.2])
  assert.deepEqual(replay.fits.map(f => f.index), recipes.map(r => r.index))
  const rows = addisProjections(run, replay, replay.fits[0], 0)
  assert.equal(rows.length, 245)
  if (process.env.PMF_OUT) fs.writeFileSync(process.env.PMF_OUT, JSON.stringify({ replay, rows }))
})

const sites = json('spartan_network/index.json').sites.filter(s => s.scans)
const load = s => siteScans(json(s.native), json(s.filters).rows, buffer(read(s.scans)))

test('every site keeps the filters the study kept', () => {
  // eligible and field blanks per site in the study of 24 December 2026, plus the 12 filters whose volume is only public
  const expected = { AEAZ: [77, 15], AUMN: [111, 20], BDDU: [46, 10], BIBU: [53, 10], CAHA: [50, 10], CASH: [47, 11], CHTS: [190, 29],
    CLST: [215, 32], CLTA: [126, 19], ETAD: [245, 37], ETBI: [53, 9], IDBD: [47, 12], ILHA: [145, 25], ILNZ: [148, 22], INDH: [207, 37],
    INJA: [106, 16], KRSE: [43, 9], KRUL: [129, 22], MXMC: [56, 10], NGIL: [12, 2], PRFJ: [84, 16], TWKA: [175, 26], TWTA: [226, 37],
    USNO: [62, 12], USPA: [165, 24], USSL: [69, 10], ZAJB: [208, 34], ZAPR: [212, 33] }
  const counts = Object.fromEntries(sites.map(s => {
    const scans = load(s)
    return [s.code, ['eligible', 'blank'].map(status => scans.filter(x => x.status === status).length)]
  }))
  assert.deepEqual(counts, expected)
})

test('a pack holds the published scans unchanged, and they score as in the study', () => {
  const site = sites.find(s => s.code === 'ZAJB'), native = json(site.native), pack = readPack(buffer(read(site.scans)))
  const { file, analyses: [a] } = native.spectra['ZAJB-0300']
  const full = decodeTrace(buffer(read(file)), a.series.raw), kept = pack.get(a.analysis_id)
  assert.ok(kept.length < full.length)
  assert.deepEqual(kept, full.slice(0, kept.length))

  const run = buildPublicRun(load(sites.find(s => s.code === 'ETAD')), json('pmf.json').rows)
  const { samples, pretoria } = buildPublicSite(run, load(sites.find(s => s.code === 'ZAPR')))
  // 10th, 50th and 90th percentile of the 212 relative errors in the study, under its two blank weightings
  const study = [[0.063221, 0.096042, 0.184152], [0.060622, 0.089331, 0.177846]]
  study.forEach((expected, mode) => [.1, .5, .9].forEach((q, i) => {
    const value = quantile(samples.map(s => s.fits[mode].residual), q)
    assert.ok(Math.abs(value - expected[i]) < 1e-4, value + ' is not ' + expected[i])
  }))
  assert.equal(pretoria.blanks.length, 13)
  assert.equal(pretoria.se.length, 1590)
})
