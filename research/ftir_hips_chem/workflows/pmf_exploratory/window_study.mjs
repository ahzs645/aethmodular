/** Calendar, scores and private files of the repeated time windows, using the gallery's own code.
 * `aeth pmf study` runs both stages and fits the shapes in between (src/pmf/study.py). Paths are private.
 *
 *   node window_study.mjs plan   STUDY.pmf WORK FIRST LAST 1,3,6,12     writes WORK/plan.json: every distinct training set
 *   node window_study.mjs finish STUDY.pmf WORK                         reads WORK/fits/*.json, writes the summaries,
 *                                                                       window profiles and the single-split network model
 */
import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { readFile, writeFile } from 'node:fs/promises'
import { createRequire } from 'node:module'
import { join } from 'node:path'
import { pathToFileURL } from 'node:url'

const app = new URL('../../../../gallery/app/', import.meta.url)
const lib = name => import(new URL(`src/lib/${name}.ts`, app))
const { identifyRun, projectPack } = await lib('fixedPmf')
const { defaults, evaluate, fingerprint, planNetwork, saveNetwork } = await lib('networkPmf')
const { asOptions, encodeProfiles, finishTemporal, openProfiles, readTemporal, schedule, temporalDefaults, testBlocks,
  windowProfiles } = await lib('temporalPmf')
const { median } = await lib('stats')
const { haversineKm } = await import(pathToFileURL(createRequire(new URL('package.json', app)).resolve('@pgmaps/geo-toolkit/calculations')))

const json = async path => JSON.parse(await readFile(path, 'utf8'))
const save = (path, text) => writeFile(path, text, { flag: 'wx', mode: 0o600 })
const data = name => new URL('public/data/' + name, app)
const hash = text => createHash('sha256').update(text).digest('hex')
/** One fit per training set, however many windows use it. */
const key = source => hash(source.train.map(s => s.id).join('\n'))

const [stage, study, work, first, last, months] = process.argv.slice(2)
const run = await identifyRun(projectPack(Uint8Array.from(await readFile(study)).buffer))
const plan = planNetwork(run, defaults, (await json(data('non_pm25_filters.json'))).ids)
const input = await fingerprint(run, plan)

/** Sites within 500 km, the limit the gallery accepts for a pooled library. */
async function neighbours() {
  const where = new Map((await json(data('spartan_network/index.json'))).sites.map(s => [s.code, s]))
  const sites = plan.splits.map(s => where.get(s.site))
  const pairs = []
  sites.forEach((p, a) => sites.forEach((q, b) => {
    if (b <= a || !p || !q) return
    const km = haversineKm(p.lat, p.lon, q.lat, q.lon)
    if (km <= 500) pairs.push({ a, b, km })
  }))
  return pairs
}

/** Each site's last two sampling dates, each tested with everything before it. */
function latest() {
  return plan.splits.flatMap(({ site, train, test }) => {
    const all = [...train, ...test]
    return [...new Set(all.map(s => s.date))].slice(-2).map(date => ({ date, test: all.filter(s => s.date === date),
      source: { site, train: all.filter(s => s.date < date), test: [] } }))
  })
}

const enough = source => source.train.length >= 2 * Number(defaults.rank)

if (stage === 'plan') {
  const pairs = await neighbours()
  const calendars = months.split(',').map(m => ({ ...temporalDefaults, first, last, months: m }))
  const sources = [...plan.splits, ...latest().map(t => t.source),
    ...calendars.flatMap(o => schedule(plan, o, pairs).tasks.map(t => t.source))].filter(enough)
  const jobs = [...new Map(sources.map(s => [key(s), { key: key(s), site: s.site, ids: s.train.map(t => t.id) }])).values()]
  await save(join(work, 'plan.json'), JSON.stringify({ input, start: plan.start, end: plan.end, pairs, calendars, jobs,
    rank: Number(defaults.rank), cap: Number(defaults.budget), starts: Number(defaults.starts) }))
  console.log(`${jobs.length} distinct training sets, ${plan.splits.length} sites, ${pairs.length} neighbouring pairs`)
} else if (stage === 'finish') {
  const { input: planned, calendars, pairs } = await json(join(work, 'plan.json'))
  assert.equal(planned, input, 'The study changed since the plan was made')
  const fits = new Map()
  const fitted = async source => {
    const id = key(source)
    if (!fits.has(id)) {
      const f = await json(join(work, 'fits', id + '.json'))
      assert.deepEqual(f.ids, source.train.map(s => s.id))
      fits.set(id, f.library)
    }
    return fits.get(id)
  }
  const score = async (source, options, tests) => evaluate({ source, options, saved: enough(source) ? await fitted(source) : undefined },
    { errors: plan.errors, tests })

  const single = []
  for (const source of plan.splits) single.push(await score(source, defaults, plan.splits.map(s => s.test)))
  await save(join(work, 'network-model.json'), JSON.stringify(await saveNetwork(plan, defaults, input, single)))

  const recent = []
  for (const { date, source, test } of latest()) {
    if (!enough(source)) continue
    const { library, scores } = await score(source, defaults, [test])
    if ('error' in library) continue
    recent.push({ site: source.site, date, train: source.train.length, test: test.length, plateau: library.trials[library.best].plateau,
      reference: median(scores[0][0]), alternative: median(scores[1][0]) })
  }
  for (const [i, options] of calendars.entries()) {
    const calendar = schedule(plan, options, pairs)
    const results = []
    for (const task of calendar.tasks) results.push(await score(task.source, asOptions(options), testBlocks(task, calendar)))
    const t = await finishTemporal(plan, options, input, calendar, results)
    // The gallery accepts the latest-date table only when every site has both of its dates.
    if (options.months === '3' && recent.length === 2 * plan.splits.length) {
      t.recent = recent
      t.digest = hash(JSON.stringify({ ...t, digest: '' }))
    }
    const text = JSON.stringify(t)
    await readTemporal(text, plan, input)
    await save(join(work, `temporal-${options.months}mo.json`), text)
    const profiles = windowProfiles(plan, run.grid, input, options, calendar, results.map(r => r.library))
    const file = await encodeProfiles(profiles)
    await openProfiles(file, plan, run.grid, input, pairs)
    await save(join(work, 'profiles', `PMF-${options.months}mo.pmfprofiles`), Buffer.from(await file.arrayBuffer()))
    console.log(`${options.months} months: ${results.length} fits, ${t.failures} failed, ${t.periods.length} windows`)
  }
} else throw Error('Choose plan or finish')
