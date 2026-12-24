/** Forward validation. All sources and targets use the same calendar boundaries. */
import { checkOptions, defaults, digest, validLibrary, type Library, type NetworkOptions, type Plan, type Result, type Split } from './networkPmf.ts'
import { median, quantile } from './stats.ts'

export const durations = ['1', '3', '6', '12'] as const
export const histories = ['All earlier', '6', '12', '24', '36'] as const
export const gaps = ['0', '1', '3'] as const
export type Timing = {
  first: string; last: string; months: typeof durations[number]
  history: typeof histories[number]; gap: typeof gaps[number]
}
export type Pair = { a: number; b: number; km: number }
export type TimingSettings = Timing & Omit<NetworkOptions, 'holdout'>
export const temporalDefaults: TimingSettings = {
  first: '2022-10', last: '2026-09', months: '3', history: 'All earlier', gap: '0',
  rank: defaults.rank, loss: defaults.loss, budget: defaults.budget, starts: defaults.starts,
}
export const asOptions = (o: TimingSettings): NetworkOptions =>
  ({ rank: o.rank, loss: o.loss, budget: o.budget, starts: o.starts, holdout: defaults.holdout })
export function monthNumber(s: string) {
  if (!/^(19|20|21)\d\d-(0[1-9]|1[0-2])$/.test(s)) throw Error('Choose a valid month.')
  return Number(s.slice(0, 4)) * 12 + Number(s.slice(5)) - 1
}
export function month(i: number) {
  return Math.floor(i / 12) + '-' + String(i % 12 + 1).padStart(2, '0')
}

export type Fold = { first: string; end: string; cut: string; from: string; splits: Split[] }
type Target = { fold: number; row: number; columns: number[] }
export type Task = { source: Split; targets: Target[] }
export type Schedule = { folds: Fold[]; tasks: Task[]; pairs: Pair[] }

export function schedule(plan: Plan, o: TimingSettings, pairs: Pair[]): Schedule {
  checkOptions(asOptions(o))
  const first = monthNumber(o.first), last = monthNumber(o.last)
  if (!durations.includes(o.months) || !histories.includes(o.history) || !gaps.includes(o.gap) ||
      first > last || last - first >= 120) throw Error('Choose a period from one month to ten years.')
  const all = plan.splits.map(s => [...s.train, ...s.test])
  const folds: Fold[] = [], tasks = new Map<string, Task>()
  const add = (source: Split, row: number, columns: number[]) => {
    // Identical training filters in a sampling gap need only one fit.
    const key = source.site + ':' + source.train.map(s => s.id).join(',')
    if (!tasks.has(key)) tasks.set(key, { source: { ...source, test: [] }, targets: [] })
    tasks.get(key)!.targets.push({ fold: folds.length, row, columns })
  }
  for (let t = first; t <= last; t += Number(o.months)) {
    const start = month(t), end = month(Math.min(t + Number(o.months), last + 1))
    const until = t - Number(o.gap), cut = month(until)
    const from = o.history === 'All earlier' ? '' : month(until - Number(o.history))
    const splits = all.map((scans, i) => ({
      site: plan.splits[i].site,
      train: scans.filter(s => s.date >= from && s.date < cut),
      test: scans.filter(s => s.date >= start && s.date < end),
    }))
    const columns = splits.flatMap((s, i) => s.test.length ? [i] : [])
    const enough = (i: number) => splits[i].train.length >= 2 * Number(o.rank)
    if (columns.length) {
      splits.forEach((s, i) => { if (enough(i)) add(s, i, columns) })
      pairs.forEach(({ a, b }, p) => {
        if (!enough(a) || !enough(b) || !splits[a].test.length || !splits[b].test.length) return
        add({ site: splits[a].site + '_' + splits[b].site, train: splits[a].train.concat(splits[b].train), test: [] },
          splits.length + p, [a, b])
      })
    }
    folds.push({ first: start, end, cut, from, splits })
  }
  return { folds, pairs, tasks: [...tasks.values()].sort((a, b) => b.source.train.length - a.source.train.length) }
}

export function testBlocks(task: Task, schedule: Schedule) {
  return task.targets.flatMap(t => t.columns.map(c => schedule.folds[t.fold].splits[c].test))
}

type Estimate = { error: number; p90: number; gap: number | null; zero: number }
type Row = { seed: number; steps: number; plateau: boolean; cells: (Estimate[] | null)[] }
export type Period = { first: string; end: string; from: string; cut: string; train: number[]; test: number[]; rows: (Row | null)[] }
export type Temporal = {
  schema: 'aeth-temporal/1'; input: string; options: TimingSettings; sites: string[]; pairs: Pair[]
  periods: Period[]; failures: number; digest: string
  recent?: { site: string; date: string; train: number; test: number; plateau: boolean; reference: number; alternative: number }[]
}

export async function finishTemporal(plan: Plan, o: TimingSettings, input: string, calendar: Schedule, results: Result[]) {
  const { folds, pairs, tasks } = calendar
  const sites = plan.splits.map(s => s.site)
  type Block = { result: Result; index: number }
  const blocks = folds.map(() => Array.from({ length: sites.length + pairs.length }, () => new Map<number, Block>()))
  let failures = 0
  tasks.forEach((task, t) => {
    const result = results[t]
    if ('error' in result.library) { failures++; return }
    let index = 0
    for (const use of task.targets) for (const c of use.columns) {
      blocks[use.fold][use.row].set(c, { result, index: index++ })
    }
  })
  const periods = folds.map(({ first, end, from, cut, splits }, f) => {
    const rows = blocks[f].map(row => {
      const firstBlock = row.values().next().value
      const lib = firstBlock?.result.library
      if (!lib || 'error' in lib) return null
      const { seed, steps, plateau } = lib.trials[lib.best]
      const cells = sites.map((_, j) => {
        const block = row.get(j)
        if (!block) return null
        const local = blocks[f][j].get(j)
        return block.result.scores.map((scores, w) => {
          const x = scores[block.index], y = local?.result.scores[w][local.index]
          return { error: median(x), p90: quantile(x, .9), zero: block.result.zeroCounts[w][block.index],
            gap: y ? median(x.map((v, k) => v - y[k])) : null }
        })
      })
      return { seed, steps, plateau, cells }
    })
    return { first, end, from, cut, train: splits.map(s => s.train.length), test: splits.map(s => s.test.length), rows }
  })
  const data: Temporal = { schema: 'aeth-temporal/1', input, options: o, sites, pairs, periods, failures, digest: '' }
  data.digest = await digest([JSON.stringify(data)])
  return data
}

export async function readTemporal(text: string, plan: Plan, input: string): Promise<Temporal> {
  const t: Temporal = JSON.parse(text)
  const bad = () => Error('Temporal results require the same intact private batch.')
  if (t?.schema !== 'aeth-temporal/1' || t.input !== input ||
    t.digest !== await digest([JSON.stringify({ ...t, digest: '' })]) ||
    JSON.stringify(t.sites) !== JSON.stringify(plan.splits.map(s => s.site)) ||
    !Array.isArray(t.pairs) || t.pairs.some(({ a, b, km }) => !Number.isInteger(a) || !Number.isInteger(b) ||
      a < 0 || b <= a || b >= t.sites.length || !Number.isFinite(km) || km < 0 || km > 500)) throw bad()
  if (t.recent) {
    if (!Array.isArray(t.recent) || t.recent.length !== 2 * t.sites.length) throw bad()
    for (const s of plan.splits) {
      const all = [...s.train, ...s.test]
      const dates = [...new Set(all.map(r => r.date))].slice(-2)
      for (const date of dates) {
        const row = t.recent.find(r => r.site === s.site && r.date === date)
        if (!row || row.train !== all.filter(r => r.date < date).length || row.test !== all.filter(r => r.date === date).length ||
          typeof row.plateau !== 'boolean' || ![row.reference, row.alternative].every(v => Number.isFinite(v) && v >= 0)) throw bad()
      }
    }
  }
  const { folds } = schedule(plan, t.options, t.pairs)
  if (folds.length !== t.periods.length) throw bad()
  for (const [i, f] of folds.entries()) {
    const p = t.periods[i]
    if (f.first !== p.first || f.end !== p.end || f.cut !== p.cut || f.from !== p.from ||
        p.rows.length !== t.sites.length + t.pairs.length ||
        f.splits.some((s, j) => s.train.length !== p.train[j] || s.test.length !== p.test[j])) throw bad()
    for (const row of p.rows) if (row) {
      if (row.cells.length !== t.sites.length || row.cells.some((cell, j) => cell && (!p.test[j] || cell.length !== 2 ||
        cell.some(x => !Number.isFinite(x.error) || !Number.isFinite(x.p90) || (x.gap !== null && !Number.isFinite(x.gap)) ||
          !Number.isInteger(x.zero) || x.zero < 0 || x.zero > p.test[j])))) throw bad()
    }
  }
  return t
}

export function summarizePeriods(periods: Period[], i: number, j: number, mode: number) {
  const blocks = periods.flatMap(p => {
    const x = p.rows[i]?.cells[j]?.[mode]
    return x ? [{ ...x, n: p.test[j], capped: !p.rows[i]!.plateau }] : []
  })
  const gaps = blocks.flatMap(x => x.gap === null ? [] : [x.gap])
  return blocks.length ? { n: blocks.reduce((s, x) => s + x.n, 0), windows: blocks.length, paired: gaps.length,
    median: median(blocks.map(x => x.error)), p90: median(blocks.map(x => x.p90)), gap: gaps.length ? median(gaps) : null,
    capped: blocks.filter(x => x.capped).length, zero: blocks.reduce((s, x) => s + x.zero, 0) } : null
}

/** What a visiting library must meet at a site before it is worth a trial (docs/pmf-gallery-guide.md). */
export const transferRule = { train: 20, test: 5, error: .15, support: .75 } as const

/** Regional screen uses only matched windows. Capped and weak-signal windows count against support. */
export function assessPair(t: Temporal, index: number, tolerance: number, minimum: number) {
  const { a, b } = t.pairs[index]
  return { ...screenPair(t, a, b, t.sites.length + index, tolerance, minimum), pool: t.sites.length + index }
}

/** The same screen for any two sites; `pool` is null when the study has no pooled fit for them. */
export function screenPair(t: Temporal, a: number, b: number, pool: number | null, tolerance: number, minimum: number) {
  const details = t.periods.map(p => {
    const ab = p.rows[a]?.cells[b], ba = p.rows[b]?.cells[a]
    const pa = pool === null ? null : p.rows[pool]?.cells[a], pb = pool === null ? null : p.rows[pool]?.cells[b]
    const aa = p.rows[a]?.cells[a], bb = p.rows[b]?.cells[b]
    const eligible = Math.min(p.train[a], p.train[b]) >= transferRule.train && Math.min(p.test[a], p.test[b]) >= transferRule.test
    const capped = [a, b, pool].some(i => i !== null && p.rows[i] && !p.rows[i]!.plateau)
    const check = (cell: Estimate[] | null | undefined, n: number) => !!cell && cell.every(s =>
      s.gap !== null && s.gap <= tolerance && s.error <= transferRule.error && s.zero * 2 < n)
    const local = check(aa, p.test[a]) && check(bb, p.test[b])
    const transfer = check(ab, p.test[b]) && check(ba, p.test[a])
    const pooled = pool === null || check(pa, p.test[a]) && check(pb, p.test[b])
    return { p, eligible, capped, local, transfer, pooled, pass: eligible && !capped && local && transfer && pooled }
  })
  const valid = details.filter(d => d.eligible)
  const support = valid.filter(d => d.pass).length
  const label = valid.length < minimum ? 'Limited overlap' : support / valid.length >= transferRule.support ? 'Candidate' : 'Keep local'
  return { a, b, support, windows: valid.length, label, details }
}

/** Subsetting complete test windows can reuse frozen fits. Never borrow a fit with a different cutoff. */
export function preset(t: Temporal, o: TimingSettings): Temporal | null {
  if (t.failures || t.options.history !== o.history || t.options.gap !== o.gap || t.options.months !== o.months ||
    t.options.rank !== o.rank || t.options.loss !== o.loss || t.options.budget !== o.budget || t.options.starts !== o.starts ||
    o.first > o.last || !/^\d{4}-(0[1-9]|1[0-2])$/.test(o.last)) return null
  const end = month(monthNumber(o.last) + 1)
  const periods = t.periods.filter(p => p.first >= o.first && p.end <= end)
  if (periods[0]?.first !== o.first || periods[periods.length - 1].end !== end) return null
  return { ...t, options: o, periods }
}

/** One record per unique training cohort, even when it serves several test windows. */
export type WindowProfiles = {
  schema: 'aeth-window-profiles/1'; input: string; options: TimingSettings; pairs: Pair[]
  grid: number[]; fits: { source: string; training: string[]; tests: string[]; library: Library }[]
}
export type TemporalRun = Temporal & { profiles: WindowProfiles }

function membership(task: Task, calendar: Schedule) {
  return { source: task.source.site, training: task.source.train.map(s => s.id),
    tests: task.targets.map(t => calendar.folds[t.fold].first) }
}

export function windowProfiles(plan: Plan, grid: Float64Array, input: string, options: TimingSettings,
  calendar: Schedule, libraries: Library[]): WindowProfiles {
  if (libraries.length !== calendar.tasks.length) throw Error('Incomplete calendar')
  return { schema: 'aeth-window-profiles/1', input, options, pairs: calendar.pairs,
    grid: Array.from(grid.subarray(plan.start, plan.end)),
    fits: calendar.tasks.map((task, i) => ({ ...membership(task, calendar), library: libraries[i] })) }
}

const maxProfileBytes = 256 * 1024 * 1024

export async function encodeProfiles(profiles: WindowProfiles) {
  // Hash the exact payload so opening does not need to stringify the large arrays again.
  const payload = new Blob([JSON.stringify(profiles)])
  if (payload.size + 65 > maxProfileBytes) throw Error('Window profiles exceed 256 MiB. Try a shorter study.')
  return new Blob([await digest([payload]), '\n', payload], { type: 'application/octet-stream' })
}

export async function openProfiles(file: Blob, plan: Plan, grid: Float64Array, input: string, pairs: Pair[]) {
  const invalid = () => Error('Choose intact window profiles for the same private file and site pairs.')
  if (file.size > maxProfileBytes) throw Error('Window profiles exceed 256 MiB.')
  const payload = file.slice(65)
  if (await file.slice(0, 65).text() !== await digest([payload]) + '\n') throw invalid()
  const model: WindowProfiles = JSON.parse(await payload.text())
  if (model?.schema !== 'aeth-window-profiles/1' || model.input !== input ||
      !Array.isArray(model.grid) || model.grid.length !== plan.end - plan.start ||
      model.grid.some((v, i) => v !== grid[plan.start + i]) ||
      !Array.isArray(model.pairs) || model.pairs.length !== pairs.length || model.pairs.some(({ a, b, km }, i) =>
        a !== pairs[i].a || b !== pairs[i].b || km !== pairs[i].km)) throw invalid()
  const calendar = schedule(plan, model.options, pairs)
  if (!Array.isArray(model.fits) || model.fits.length !== calendar.tasks.length) throw invalid()
  model.fits.forEach(({ source, training, tests, library }, i) => {
    const task = calendar.tasks[i]
    if (JSON.stringify({ source, training, tests }) !== JSON.stringify(membership(task, calendar)) ||
        !validLibrary(library, plan, task.source, asOptions(model.options))) throw invalid()
  })
  return model
}
