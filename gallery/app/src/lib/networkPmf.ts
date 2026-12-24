/** Temporal transfer experiment. One split per target, shared by every source including itself. */
import type { IdentifiedRun, Projection } from './fixedPmf.ts'
import { ranks, starts, losses, budgets, fitShapes, projection, type Settings } from './sitePmf.ts'
import { median, quantile } from './stats.ts'

export const holdouts = ['10', '20', '30'] as const
export type NetworkOptions = Required<Pick<Settings, 'rank' | 'loss' | 'budget' | 'starts'>> & {
  holdout: typeof holdouts[number]
}
export const defaults: NetworkOptions = { rank: '5', loss: 'Quadratic', budget: '6000', starts: '3', holdout: '20' }
export const sameOptions = (a: NetworkOptions, b: NetworkOptions) =>
  a.rank === b.rank && a.loss === b.loss && a.budget === b.budget && a.starts === b.starts && a.holdout === b.holdout

type Trial = ReturnType<typeof fitShapes>['trial']
export type Library = { profiles: number[][]; trials: Trial[]; best: number } | { error: string }
export type NetworkModel = {
  schema: 'aeth-network-pmf/1'; options: NetworkOptions; input: string; sites: string[]; libraries: Library[]; digest: string
}
type Scan = { id: string; date: string; x: Float64Array; norm: number }
export type Split = { site: string; train: Scan[]; test: Scan[] }
export type Plan = { splits: Split[]; errors: Float64Array[]; start: number; end: number; omitted: string[] }
export type Job = { source: Split; options: NetworkOptions; saved?: Library }
export type TestSet = { errors: Float64Array[]; tests: Scan[][] }
export type Result = { library: Library; scores: number[][][]; zeroCounts: number[][] }
export type Experiment = { plan: Plan; model: NetworkModel; results: Result[] }

export function checkOptions(o: NetworkOptions) {
  if (!o || !ranks.includes(o.rank) || !losses.includes(o.loss) || !starts.includes(o.starts) ||
      !budgets.includes(o.budget) || !holdouts.includes(o.holdout)) throw Error('Invalid network settings.')
}

export function planNetwork(run: IdentifiedRun, options: NetworkOptions, nonPm25: Readonly<Record<string, string>>): Plan {
  checkOptions(options)
  const omitted: string[] = []
  const sites = new Map<string, [string, Projection][]>()
  let start = 0, end = run.grid.length
  for (const [id, s] of run.byId) {
    if (nonPm25[id]) { omitted.push(id); continue }
    const code = id.slice(0, 4)
    if (!sites.has(code)) sites.set(code, [])
    sites.get(code)!.push([id, s])
    start = Math.max(start, s.start)
    end = Math.min(end, s.start + s.n)
  }
  if (end - start < .98 * run.grid.length || !sites.size) throw Error('No common PM2.5 grid.')
  const splits = [...sites.keys()].sort().map(site => {
    const scans = sites.get(site)!.map(([id, s]) => {
      // Use compact copies so sending one job to a worker never clones the whole private bundle.
      const x = s.x.slice(start - s.start, end - s.start)
      let norm = 0
      for (let j = 0; j < x.length; j++) norm += x[j] * x[j]
      if (!(norm > 0 && Number.isFinite(norm))) throw Error('Undefined relative error for ' + id)
      return { id, date: s.date, x, norm }
    }).sort((a, b) => a.date.localeCompare(b.date) || a.id.localeCompare(b.id))
    let cut = scans.length - Math.max(1, Math.floor(scans.length * Number(options.holdout) / 100))
    while (cut > 0 && scans[cut - 1].date === scans[cut].date) cut--
    return { site, train: scans.slice(0, cut), test: scans.slice(cut) }
  })
  return { splits, errors: run.errors.map(e => e.slice(start, end)), start, end, omitted }
}

function fit(source: Split, options: NetworkOptions, se: Float64Array): Library {
  const rank = Number(options.rank)
  if (source.train.length < 2 * rank) return { error: 'Fewer than two training filters per factor.' }
  const x = source.train.map(s => s.x)
  const trials: Trial[] = []
  let best = 0, profiles: number[][] = []
  for (const seed of [1, 10, 100].slice(0, Number(options.starts))) {
    const result = fitShapes(x, se, rank, options.loss === 'Huber', seed, () => {}, Number(options.budget))
    trials.push(result.trial)
    if (trials.length === 1 || result.trial.objective < trials[best].objective) {
      best = trials.length - 1
      profiles = result.profiles
    }
  }
  return { profiles, trials, best }
}

export function evaluate({ source, options, saved }: Job, { errors, tests }: TestSet): Result {
  try {
    const library = saved ?? fit(source, options, errors[0])
    if ('error' in library) return { library, scores: [], zeroCounts: [] }
    const profiles = library.profiles.map(row => new Float64Array(row))
    const zeroCounts = errors.map(() => tests.map(() => 0))
    const scores = errors.map((se, w) => {
      const solve = projection(profiles, se)
      return tests.map((test, j) => test.map(s => {
        const { coef, residual: value } = solve(s.x, s.norm)
        if (coef.every(v => v === 0)) zeroCounts[w][j]++
        if (!Number.isFinite(value)) throw Error('Invalid projection.')
        return value
      }))
    })
    return { library, scores, zeroCounts }
  } catch (e) {
    return { library: { error: e instanceof Error ? e.message : 'Fit failed.' }, scores: [], zeroCounts: [] }
  }
}

export async function digest(parts: BlobPart[]) {
  const bytes = await crypto.subtle.digest('SHA-256', await new Blob(parts).arrayBuffer())
  return Array.from(new Uint8Array(bytes), b => b.toString(16).padStart(2, '0')).join('')
}

export async function fingerprint(run: IdentifiedRun, plan: Plan) {
  if (!run.version || !globalThis.crypto?.subtle) throw Error('Use localhost or HTTPS to check the private file.')
  const scans = plan.splits.flatMap(s => [...s.train, ...s.test])
  return digest([run.version, JSON.stringify([plan.start, plan.end, scans.map(s => [s.id, s.date])]),
    ...scans.map(s => s.x.buffer as ArrayBuffer)])
}

export async function saveNetwork(plan: Plan, options: NetworkOptions, input: string, results: Result[]) {
  // Normalize settings order for identical identifiers across CLI and browser runs.
  const { rank, loss, budget, starts, holdout } = options
  const model: NetworkModel = { schema: 'aeth-network-pmf/1', options: { rank, loss, budget, starts, holdout },
    input, sites: plan.splits.map(s => s.site),
    libraries: results.map(r => r.library), digest: '' }
  model.digest = await digest([JSON.stringify(model)])
  return model
}

export async function openNetwork(run: IdentifiedRun, nonPm25: Readonly<Record<string, string>>, text: string) {
  const model: NetworkModel = JSON.parse(text)
  const invalid = () => Error('Use an intact network model with the same filters, grid and blank weights.')
  if (model?.schema !== 'aeth-network-pmf/1' || model.digest !== await digest([JSON.stringify({ ...model, digest: '' })])) throw invalid()
  const plan = planNetwork(run, model.options, nonPm25)
  if (model.input !== await fingerprint(run, plan) || !Array.isArray(model.libraries) ||
      model.libraries.length !== plan.splits.length || JSON.stringify(model.sites) !== JSON.stringify(plan.splits.map(s => s.site))) throw invalid()
  if (!model.libraries.every((l, i) => validLibrary(l, plan, plan.splits[i], model.options))) throw invalid()
  return { model, plan }
}

export function validLibrary(l: Library, plan: Plan, source: Split, o: NetworkOptions) {
  if (l && 'error' in l && typeof l.error === 'string') return true
  if (!l || 'error' in l || source.train.length < 2 * Number(o.rank) ||
      !Array.isArray(l.profiles) || l.profiles.length !== Number(o.rank) || !l.profiles.every(h =>
        Array.isArray(h) && h.length === plan.end - plan.start && h.every(v => Number.isFinite(v) && v >= 0) &&
        Math.abs(h.reduce((a, b) => a + b, 0) - 1) < 1e-8) ||
      !Array.isArray(l.trials) || l.trials.length !== Number(o.starts) || !Number.isInteger(l.best) || !l.trials[l.best] ||
      l.trials.some((t, j) => !t || !Number.isFinite(t.objective) || t.objective < l.trials[l.best].objective ||
        !Number.isInteger(t.steps) || t.steps < 0 || t.steps > Number(o.budget) || t.seed !== 10 ** j || typeof t.plateau !== 'boolean')) return false
  return true
}

export function summarize(results: Result[], i: number, j: number, mode: number, limit: number) {
  const scores = results[i].scores[mode]?.[j], local = results[j].scores[mode]?.[j]
  if (!scores?.length) return null
  const passed = scores.filter(v => v <= limit + 1e-12).length
  return { zero: results[i].zeroCounts[mode][j], median: median(scores), p90: quantile(scores, .9), passed, fraction: passed / scores.length,
    delta: local ? median(scores.map((v, k) => v - local[k])) : null }
}
