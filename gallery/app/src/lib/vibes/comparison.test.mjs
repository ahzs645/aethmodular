import { test } from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { createHash } from 'node:crypto'
import { gunzipSync } from 'node:zlib'
import { checkComparison, compareScan, decodeScan, DEFAULT_SCANS, formatECChange, sampleOption, sampleOptions } from './comparison.ts'
import { percentChange } from '../stats.ts'
import { gridWavenumbers } from './resample.ts'
import { VibesSolver } from './solver.ts'

const read = name => readFileSync(new URL('../../../public/data/experimental/' + name, import.meta.url))
const data = JSON.parse(read('vibes_comparison.json'))
const meta = JSON.parse(read('vibes_background.json'))
const model = read('vibes_background.bin')
const wn = gridWavenumbers(meta.grid)
const near = (v, target, tol) => assert.ok(Math.abs(v - target) <= tol, v + ' vs ' + target)

const entries = checkComparison(data, meta)
const block = s => {
  const bytes = gunzipSync(read('../' + data.blocks[s.block]))
  return bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength)
}
const scan = entry => decodeScan(entry, block(entry), wn.length)

test('the fixed-σ picker groups samples and exposes no Newton change in labels, hover or search', () => {
  const fixed = sampleOptions(entries, 'fixed')
  assert.deepEqual(fixed.slice(0, 2).map(o => o.key), DEFAULT_SCANS)
  assert.ok(fixed.every(o => /^#\d+$/.test(o.hint) && !/%|increase|decrease|→|EC change/i.test(Object.values(o).join(' '))))
  assert.equal(fixed.find(o => o.key === 'AUMN-0011').hint, '#3075')
  assert.equal(sampleOptions(entries, 'presets').find(o => o.key === 'AUMN-0011').hint, '−29.98 %')
})

test('rank EC shifts by unrounded magnitude while preserving their direction and the starting pair', () => {
  const ranked = sampleOptions(entries, 'change')
  const byId = new Map(entries.map(s => [s.id, s]))
  const paired = entries.filter(s => s.type === 'PM2.5')
  assert.ok(paired.every(s => Number.isFinite(s.referenceEC) && Number.isFinite(s.refitEC)))
  const eligible = paired.filter(s => s.referenceEC > 0)
  assert.equal(eligible.length, 3753)
  let previous = Infinity
  for (const [i, option] of ranked.entries()) {
    const s = byId.get(option.key)
    if (i >= eligible.length) {
      assert.equal(option.hint, '—')
      assert.equal(s.ecChange, null)
      continue
    }
    const pct = 100 * (s.refitEC / s.referenceEC - 1)
    near(s.ecChange, pct, 1e-10)
    assert.ok(Math.abs(s.ecChange) <= previous)
    previous = Math.abs(s.ecChange)
  }
  assert.deepEqual(ranked.slice(0, 4).map(o => [o.key, o.hint]), [
    ['AUMN-0011', '−29.98 %'], ['AUMN-0012', '−29.28 %'], ['CLST-0235', '−24.44 %'], ['ETAD-0053', '−23.01 %'],
  ])
  assert.match(ranked[0].detail, /Lot 241/)
  assert.equal(ranked.find(o => o.hint.startsWith('+')).hint, '+16.52 %')
  assert.equal(ranked.find(o => o.key === 'ETAD-0001').hint, '−0.0003 %')
  assert.deepEqual(sampleOptions(entries, 'presets').slice(0, 2).map(o => o.key), DEFAULT_SCANS)
  assert.equal(formatECChange(percentChange(0, 2)), '—')
  assert.equal(formatECChange(percentChange(-1, 2)), '—')
  assert.equal(formatECChange(percentChange(null, 1)), '—')
  assert.equal(formatECChange(percentChange(3, 3)), '0 %')
})

test('the comparison distinguishes repeats and indexes every scan in the SPARTAN library', () => {
  assert.equal(createHash('sha256').update(model).digest('hex'), data.background_sha256)
  assert.deepEqual(entries.slice(0, 2).map(s => s.id), DEFAULT_SCANS)
  assert.deepEqual(entries.slice(0, 2).map(s => s.analysis), [686, 3200])
  assert.equal(data.calibration.components, 4)
  assert.equal(entries.filter(s => s.group.startsWith('Of interest')).length, 9)
  assert.equal(entries.filter(s => s.flagged).length, 155)
  assert.equal(entries.filter(s => s.sigma === null).length, 3)
  assert.equal(new Set(entries.map(s => s.id)).size, entries.length)
  const byAnalysis = new Map(entries.map(s => [s.analysis, s]))
  const index = JSON.parse(read('../spartan_network/index.json'))
  for (const site of index.sites) {
    const native = JSON.parse(gunzipSync(read('../' + site.native)))
    for (const [key, item] of Object.entries(native.spectra)) for (const a of item.analyses) {
      const scan = byAnalysis.get(+a.analysis_id)
      assert.equal(scan.key, key)
      assert.equal(scan.filter, a.filter_id)
      assert.equal(scan.type, a.filter_type)
      assert.equal(scan.city, site.name)
      assert.equal(scan.qc, +a.qc)
      byAnalysis.delete(scan.analysis)
    }
  }
  assert.equal(byAnalysis.size, 0)
  assert.deepEqual(entries.filter(s => s.key === 'AEAZ-0161').map(s => s.id), ['AEAZ-0161@3371', 'AEAZ-0161@3372'])
  assert.match(sampleOption(entries[0]).label, /Early stop/)
  assert.match(sampleOption(entries[1]).label, /Comparison/)
  assert.throws(() => checkComparison(data, { ...meta, rank: 40 }), /do not match/)
  assert.throws(() => checkComparison(data, { ...meta, sha256: '' }), /do not match/)
  assert.throws(() => checkComparison({ ...data, scans: [] }, meta), /Incomplete/)
  assert.throws(() => decodeScan(entries[0], block(entries[0]).slice(0, 4), wn.length), /does not match/)
  assert.throws(() => decodeScan({ ...entries[0], analysis: 123 }, block(entries[0]), wn.length), /does not match/)
})

test('all blocks unpack to their original analyses on the exact model grid', () => {
  const groups = Map.groupBy(entries, s => s.block)
  assert.equal(groups.size, data.blocks.length)
  for (const [id, group] of groups) {
    const bytes = block(group[0])
    const hash = createHash('sha256').update(new Uint8Array(bytes)).digest('hex').slice(0, 20)
    assert.ok(data.blocks[id].endsWith('/' + hash + '.bin.gz'))
    for (const entry of group) {
      const s = decodeScan(entry, bytes, wn.length)
      if (!s.baseline) { assert.equal(s.referenceEC, null); continue }
      let ec = data.calibration.intercept
      for (let j = 0; j < wn.length; j++) ec += (s.raw[j] - s.baseline[j] - data.calibration.mean[j]) * data.calibration.coefficient[j]
      near(ec, s.referenceEC, 1e-7)
    }
  }
})

test('the solver reproduces the Addis examples and handles supplements, alternate lots and unavailable originals', async () => {
  const bg = new Float64Array(model.buffer.slice(model.byteOffset, model.byteOffset + model.byteLength))
  const solver = await VibesSolver.create(readFileSync(new URL('./vibes_wasm.wasm', import.meta.url)), bg.subarray(wn.length), bg.subarray(0, wn.length), wn.length, meta.rank)
  for (const entry of entries.filter(s => !s.group.startsWith('Library') || [739, 5213, 3371, 3372, 3075, 3076, 5084, 549].includes(s.analysis))) {
    const s = scan(entry)
    if (s.sigma === null) {
      const result = compareScan(s, wn, data.calibration, solver.fit(s.raw, meta.tau), true)
      assert.equal(result.saved, null)
      assert.equal(result.maxDiff, null)
      assert.equal(result.fit.certified, true)
      continue
    }
    const fixed = solver.fit(s.raw, meta.tau, s.sigma)
    const refit = solver.fit(s.raw, meta.tau)
    const compare = (r, fit) => compareScan(s, wn, data.calibration, r, fit)
    const control = compare(fixed, false)
    const { saved, live } = compare(refit, true)
    assert.ok(control.maxDiff < 1e-5)
    if (s.group.startsWith('Library')) continue
    assert.ok(control.maxDiff < 3e-6)
    if (s.id === 'ETAD-0166') near(control.live.ec - saved.ec, 0.000118219, 1e-8)
    assert.ok(refit.elbo > s.elbo)
    if (s.flagged) {
      assert.ok(live.quiet < saved.quiet && live.ec < saved.ec)
      assert.ok(refit.sigma < s.sigma)
    }
    if (s.analysis === 686) {
      near(control.maxDiff, 1.49e-8, 1e-10)
      near(refit.sigma, 0.000420343, 1e-9)
      near(saved.quiet, 2.2057, 0.0001)
      near(live.quiet, 0.08414, 0.00001)
      near(saved.ec, 10.638066, 1e-6)
      near(live.ec, 8.190145, 1e-6)
      assert.throws(() => compare({ ...refit, certified: false }, true), /solver checks/)
      assert.throws(() => compare({ ...refit, sigma: Infinity }, true), /solver checks/)
      assert.throws(() => compare({ ...refit, status: 'iteration limit' }, true), /solver checks/)
      assert.throws(() => compare(refit, false), /solver checks/)
      assert.throws(() => compareScan(s, wn, { ...data.calibration, intercept: 5 }, refit, true), /calibration/)
    } else if (s.analysis === 3200) {
      near(control.maxDiff, 1.54e-8, 1e-10)
      near(refit.elbo - s.elbo, 0.03388, 0.00001)
      near(live.ec, 8.996106, 1e-6)
      near(live.ec, saved.ec, 0.00004)
    }
  }
})
