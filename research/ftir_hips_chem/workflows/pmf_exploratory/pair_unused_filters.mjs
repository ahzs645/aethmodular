/** Do Johannesburg and Pretoria share a spectral library on filters kept out of training?
 * Uses only the scans the gallery publishes, with the gallery's own preparation, fit and score.
 *
 *   node pair_unused_filters.mjs OUT.json        under 3 minutes on 6 cores
 *
 * Rules, written on 24 December 2026 before any score was seen:
 *   Libraries   Five factors, quadratic loss, seeds 1, 10 and 100, at most 6,000 sweeps, Addis blank errors. "main" trains on
 *               every dated filter to 30 November 2025. "earlier" trains only on dates before the Johannesburg cartridge
 *               of ZAJB-0217, so the undated 2024 filters are later than everything it saw.
 *   Tests       Pretoria: the filters dated after 30 November 2025. Both sites: PM2.5 filters with an accepted scan that
 *               were never used because the record has no date or volume. The error is relative, so it needs neither.
 *   Loaded      An undated filter counts only when its corrected spectrum is larger than that of every field blank of its
 *               site. The eighth filter of a cartridge is left out, because that place usually holds PM10.
 *   Pass        The rule of the gallery's pair screen, under both blank weightings: at least five tests, median error at
 *               most 15 %, median paired gap to the site's own library at most 2 points (1 point is the strict version),
 *               fewer than half zero fits, and every library at a plateau. The pair passes only if both sites pass.
 *   Control     The same tests scored by every other site's library. If most of them pass too, a pass says little
 *               about this pair.
 */
import { readFileSync, writeFileSync } from 'node:fs'
import { availableParallelism } from 'node:os'
import { isMainThread, parentPort, Worker, workerData } from 'node:worker_threads'
import { gunzipSync } from 'node:zlib'

const app = new URL('../../../../gallery/app/', import.meta.url)
const lib = name => import(new URL(`src/lib/${name}.ts`, app))
const { defaults, evaluate } = await lib('networkPmf')

if (!isMainThread) {
  const { batch } = workerData
  parentPort.on('message', job => parentPort.postMessage(evaluate(job, batch)))
} else {
  const { buildPublicRun, correctScans, ontoModel } = await lib('publicPmf')
  const { noVolume, siteScans } = await lib('publicScans')
  const { median } = await lib('stats')
  const { transferRule } = await lib('temporalPmf')
  const read = path => { const b = readFileSync(new URL('public/data/' + path, app)); return path.endsWith('.gz') ? gunzipSync(b) : b }
  const json = path => JSON.parse(read(path))
  const buffer = b => b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength)
  const size = x => Math.hypot(...x)
  const cutoff = '2025-11-30', pair = ['ZAJB', 'ZAPR'], gaps = { usual: .02, strict: .01 }
  const pm10 = json('non_pm25_filters.json').ids, base = id => id.slice(0, 9)

  const network = json('spartan_network/index.json').sites.filter(s => s.scans)
  const scansOf = site => siteScans(json(site.native), json(site.filters).rows, buffer(read(site.scans)))
  const model = buildPublicRun(scansOf(network.find(s => s.code === 'ETAD')), json('pmf.json').rows)
  const sites = network.map(site => {
    const unused = s => s.type === 'PM2.5' && s.reason === noVolume && !s.id.endsWith('-8') && pair.includes(site.code)
    const { grid, corrected } = correctScans(scansOf(site), s => s.status === 'eligible' || s.status === 'blank' || unused(s))
    const rows = corrected.filter(({ scan }) => !pm10[base(scan.id)]).map(({ scan, x }) => ({ ...scan, y: null, ...ontoModel(model.grid, grid, x) }))
    const floor = Math.max(...rows.filter(r => r.status === 'blank').map(r => size(r.x)))
    return { code: site.code, floor, dated: rows.filter(r => r.status === 'eligible').sort((a, b) => a.date.localeCompare(b.date) || a.id.localeCompare(b.id)),
      undated: rows.filter(unused).map(r => ({ ...r, signal: size(r.x) / floor })) }
  }).filter(s => s.dated.length)
  const all = sites.flatMap(s => [...s.dated, ...s.undated])
  const start = Math.max(...all.map(r => r.start)), end = Math.min(...all.map(r => r.start + r.n))
  const scan = r => { const x = r.x.slice(start - r.start, end - r.start); return { id: r.id, date: r.date, x, norm: x.reduce((a, v) => a + v * v, 0) } }
  const [jnb, pta] = pair.map(c => sites.find(s => s.code === c))
  const before = jnb.dated.filter(r => r.id < 'ZAJB-0217').at(-1).date

  const loaded = s => s.undated.filter(r => r.signal > 1)
  const cartridge2024 = r => r.id >= 'ZAJB-0217' && r.id < 'ZAJB-0239'
  const tests = [
    { key: 'pretoria-2026', site: 'ZAPR', libraries: 'main', rows: pta.dated.filter(r => r.date > cutoff) },
    { key: 'pretoria-undated', site: 'ZAPR', libraries: 'main', rows: loaded(pta) },
    { key: 'johannesburg-undated', site: 'ZAJB', libraries: 'main', rows: loaded(jnb) },
    { key: 'johannesburg-latest', site: 'ZAJB', libraries: 'main', rows: loaded(jnb).filter(r => r.id > 'ZAJB-0308') },
    { key: 'johannesburg-2024-forward', site: 'ZAJB', libraries: 'earlier', rows: loaded(jnb).filter(cartridge2024) },
  ]
  const until = (s, last, strict) => s.dated.filter(r => strict ? r.date < last : r.date <= last).map(scan)
  const jobs = [
    ...sites.map(s => ({ set: 'main', name: s.code, train: until(s, cutoff) })),
    { set: 'main', name: 'Pooled', train: [...until(jnb, cutoff), ...until(pta, cutoff)] },
    ...[jnb, pta].map(s => ({ set: 'earlier', name: s.code, train: until(s, before, true) })),
    { set: 'earlier', name: 'Pooled', train: [...until(jnb, before, true), ...until(pta, before, true)] },
  ].filter(j => j.train.length >= 2 * Number(defaults.rank)).sort((a, b) => b.train.length - a.train.length)
  const batch = { errors: model.errors.map(e => e.slice(start, end)), tests: tests.map(t => t.rows.map(scan)) }

  let next = 0
  await Promise.all(Array.from({ length: Math.min(6, availableParallelism() - 2) }, () => new Promise((resolve, reject) => {
    const worker = new Worker(new URL(import.meta.url), { workerData: { batch } })
    let job
    const send = () => {
      job = jobs[next++]
      if (!job) { worker.terminate(); resolve(); return }
      worker.postMessage({ source: { site: job.name, train: job.train, test: [] }, options: defaults })
    }
    worker.on('message', result => { job.result = result; console.log(job.set, job.name, job.train.length, result.library.error ?? result.library.trials.map(t => t.steps).join(' ')); send() })
    worker.on('error', reject)
    send()
  })))

  const describe = (job, t, i, local) => {
    const { library, scores, zeroCounts } = job.result
    if ('error' in library) return { library: job.name, error: library.error }
    const plateau = library.trials[library.best].plateau && local.result.library.trials[local.result.library.best].plateau
    const weights = scores.map((w, m) => {
      const gap = w[i].map((v, k) => v - local.result.scores[m][i][k])
      return { median: median(w[i]), gap: median(gap), gapRange: [Math.min(...gap), Math.max(...gap)], errors: w[i], zero: zeroCounts[m][i] }
    })
    const passes = limit => t.rows.length >= transferRule.test && plateau && weights.every(w =>
      w.median <= transferRule.error && w.gap <= limit && 2 * w.zero < t.rows.length)
    return { library: job.name, trained: job.train.length, plateau, weights, usual: passes(gaps.usual), strict: passes(gaps.strict) }
  }
  const out = { written: new Date().toISOString().slice(0, 10), cutoff, before, channels: end - start, limits: { ...transferRule, ...gaps },
    undated: [jnb, pta].flatMap(s => s.undated.map(r => ({ id: r.id, signal: r.signal, used: r.signal > 1 }))),
    tests: tests.map((t, i) => {
      const set = jobs.filter(j => j.set === t.libraries), local = set.find(j => j.name === t.site)
      return { key: t.key, site: t.site, libraries: t.libraries, filters: t.rows.map(r => ({ id: r.id, date: r.date })),
        rows: t.rows.length ? set.map(j => describe(j, t, i, local)) : [] }
    }) }
  writeFileSync(process.argv[2], JSON.stringify(out, null, 1))
}
