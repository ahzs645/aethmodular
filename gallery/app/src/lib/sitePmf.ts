/** Exploratory local spectral fits. No mass scale or source names are inferred from shapes. */
import { coefficients, type IdentifiedRun, type Projection } from './fixedPmf.ts'
import { baseFilterId } from './filterId.ts'
import { quantile } from './stats.ts'

export const ranks = ['2', '5', '7'] as const
export const losses = ['Quadratic', 'Huber'] as const
export const screens = ['Upper 85%', 'All eligible'] as const
export const budgets = ['600', '6000'] as const
export const starts = ['1', '3'] as const
export type Settings = {
  site: string; year: string; rank: typeof ranks[number]; loss: typeof losses[number]
  screen: typeof screens[number]; budget?: typeof budgets[number]; starts: typeof starts[number]; blanks: 'Local' | 'Reference'
}
type Trial = { seed: number; objective: number; steps: number; plateau: boolean }
export type SiteModel = {
  schema: 'aeth-site-pmf/1'; options: Settings; reference: string; start: number; grid: number[]
  used: string[]; screened: number; blanks: string[]; se: number[]; profiles: number[][]
  trials: Trial[]; best: number; digest: string
}
export type Pair = { addis: number; local: number; addisCoef: number[]; localCoef: number[] }
export type Comparison = { model: SiteModel; pairs: Map<string, Pair[]>; elapsed: number }
type Update = (message: string) => void

function checkSettings(o: Settings) {
  if (!o || o.site === 'ETAD' || !/^[A-Z]{4}$/.test(o.site) || !/^20\d{2}$/.test(o.year) ||
      !ranks.includes(o.rank) || !losses.includes(o.loss) || !screens.includes(o.screen) ||
      !starts.includes(o.starts) || !budgets.includes(o.budget ?? '600') || !(o.blanks === 'Reference' || (o.blanks === 'Local' && o.site === 'ZAPR'))) {
    throw Error('Invalid site model settings.')
  }
}

export function trainingSet(run: IdentifiedRun, o: Settings) {
  checkSettings(o)
  // Split on the prepared scan date before computing the lower signal limit. Leave future scans untouched.
  const early = [...run.byId.values()].filter(s => s.id.startsWith(o.site + '-') && !s.ref && s.date.slice(0, 4) <= o.year)
    .sort((a, b) => a.date.localeCompare(b.date) || a.id.localeCompare(b.id))
  const signal = early.map(s => {
    let sum = 0
    for (let j = 0; j < s.n; j++) {
      const w = run.grid[j + s.start]
      if ((w > 1650 && w < 1800) || (w > 2800 && w < 3000)) sum += Math.max(0, s.x[j])
    }
    return sum
  })
  const cutoff = o.screen === 'Upper 85%' ? quantile(signal, .15) : 0
  const rows = early.filter((_, i) => signal[i] >= cutoff)
  const start = rows.reduce((n, s) => Math.max(n, s.start), 0)
  const end = rows.reduce((n, s) => Math.min(n, s.start + s.n), run.grid.length)
  return { rows, screened: early.length - rows.length, start, end }
}

// Cyclic nonnegative coordinate descent, holding the Huber IRLS weights fixed for a full sweep.
// R always contains signed, uncertainty-scaled X − GH. Only the initialization uses positive parts.
export function fitShapes(x: Float64Array[], se: Float64Array, rank: number, huber: boolean, seed: number,
  tick: (step: number) => void, cap = 600) {
  const n = x.length, m = se.length, size = n * m
  let state = seed
  const random = () => ((state = (Math.imul(state, 1664525) + 1013904223) >>> 0) / 4294967296) * 1.6 + .2
  const residual = new Float64Array(size), mean = new Float64Array(m)
  const weights = new Float64Array(size).fill(1)
  for (let i = 0, t = 0; i < n; i++) for (let j = 0; j < m; j++, t++) {
    residual[t] = x[i][j] / se[j]
    mean[j] += Math.max(0, residual[t]) / n
  }
  const h = Array.from({ length: rank }, () => mean.map(v => v * random() / rank))
  const g = h.map(() => Float64Array.from({ length: n }, random))
  for (let k = 0; k < rank; k++) {
    for (let i = 0, t = 0; i < n; i++) for (let j = 0; j < m; j++, t++) residual[t] -= g[k][i] * h[k][j]
  }
  const num = new Float64Array(m), den = new Float64Array(m)
  let objective = Infinity, last = Infinity, stable = 0, steps = 0
  for (let step = 0; step <= cap; step++) {
    if (huber || step % 10 === 0 || step === cap) {
      let q = 0
      for (let t = 0; t < size; t++) {
        const v = Math.abs(residual[t])
        if (huber) weights[t] = v > 4 ? 4 / v : 1
        q += huber && v > 4 ? 8 * v - 16 : v * v
      }
      if (!Number.isFinite(q) || q > objective * (1 + 1e-9) + 1e-8) throw Error('Unstable fit. Try fewer factors.')
      objective = q
      if (step % 10 === 0) {
        stable = last - q <= 1e-6 * Math.max(1, last) && Number.isFinite(last) ? stable + 1 : 0
        last = q
        tick(step)
      }
    }
    steps = step
    if (stable >= 3 || step === cap) break
    for (let k = 0; k < rank; k++) {
      const a = g[k], b = h[k]
      for (let i = 0; i < n; i++) {
        const off = i * m
        let d = 0, v = 0
        for (let j = 0; j < m; j++) {
          const w = b[j] * weights[off + j]
          d += w * b[j]
          v += w * residual[off + j]
        }
        const next = d ? Math.max(0, a[i] + v / d) : 0
        const delta = next - a[i]
        a[i] = next
        for (let j = 0; j < m; j++) residual[off + j] -= delta * b[j]
      }
    }
    for (let k = 0; k < rank; k++) {
      const a = g[k], b = h[k]
      num.fill(0)
      den.fill(0)
      for (let i = 0, t = 0; i < n; i++) for (let j = 0; j < m; j++, t++) {
        const w = a[i] * weights[t]
        den[j] += w * a[i]
        num[j] += w * residual[t]
      }
      for (let j = 0; j < m; j++) {
        const next = den[j] ? Math.max(0, b[j] + num[j] / den[j]) : 0
        num[j] = next - b[j]
        b[j] = next
      }
      for (let i = 0, t = 0; i < n; i++) for (let j = 0; j < m; j++, t++) residual[t] -= a[i] * num[j]
    }
  }
  const profiles = h.map(row => {
    const physical = row.map((v, j) => v * se[j])
    const total = physical.reduce((a, b) => a + b, 0)
    if (!(total > 0)) throw Error('A factor collapsed. Try fewer factors or a longer training period.')
    return Array.from(physical, v => v / total)
  })
  return { profiles, trial: { seed, objective, steps, plateau: stable >= 3 } }
}

async function digest(model: SiteModel) {
  // UI controls and scripts can construct identical settings in different key orders.
  const { site, year, screen, rank, starts, blanks, budget, loss } = model.options
  const options = { site, year, screen, rank, starts, blanks, budget, loss }
  const bytes = new TextEncoder().encode(JSON.stringify({ ...model, options, digest: '' }))
  return Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256', bytes)), b => b.toString(16).padStart(2, '0')).join('')
}

export type FitTask = { x: Float64Array[]; se: Float64Array; rank: number; huber: boolean; seed: number; cap: number }
type FitStart = (task: FitTask, tick: (step: number) => void) => Promise<ReturnType<typeof fitShapes>>
const serial: FitStart = async ({ x, se, rank, huber, seed, cap }, tick) => fitShapes(x, se, rank, huber, seed, tick, cap)

export async function trainSite(run: IdentifiedRun, options: Settings, update: Update, fit: FitStart = serial): Promise<SiteModel> {
  const { rows, screened, start, end } = trainingSet(run, options)
  const rank = Number(options.rank)
  if (rows.length < 2 * rank || end - start < rank) throw Error('Need at least two training filters per factor and a common grid.')
  const local = options.blanks === 'Local'
  const pool = run.pretoria
  if (local && (!pool || pool.start > start || pool.start + pool.se.length < end)) throw Error('Choose Reference errors or a bundle with Pretoria blanks.')
  const se = local ? new Float64Array(pool!.se.slice(start - pool!.start, end - pool!.start)) : run.errors[0].slice(start, end)
  // Copy just the training slices. A subarray would clone the entire network buffer per start.
  const x = rows.map(s => s.x.slice(start - s.start, end - s.start))
  const cap = Number(options.budget ?? '600')
  const seeds = [1, 10, 100].slice(0, Number(options.starts))
  const progress = seeds.map(() => '0')
  const report = (i: number, value: string) => {
    progress[i] = value
    update('Sweeps per start · ' + progress.join(' / ') + ' · maximum ' + cap)
  }
  const results = await Promise.all(seeds.map(async (seed, i) => {
    const result = await fit({ x, se, rank, huber: options.loss === 'Huber', seed, cap }, step => {
      if (step % 100 === 0) report(i, String(step))
    })
    report(i, result.trial.steps + ' ✓')
    return result
  }))
  // Keep seed order even on a tie, independent of which thread finishes first.
  const trials = results.map(r => r.trial)
  const best = trials.reduce((winner, t, i) => t.objective < trials[winner].objective ? i : winner, 0)
  const profiles = results[best].profiles
  const model: SiteModel = { schema: 'aeth-site-pmf/1', options, reference: run.version, start, grid: Array.from(run.grid.slice(start, end)),
    used: rows.map(s => baseFilterId(s.id)), screened, blanks: local ? pool!.blanks : run.weights[0].blanks,
    se: Array.from(se), profiles, trials, best, digest: '' }
  model.digest = await digest(model)
  return model
}

export async function readModel(run: IdentifiedRun, text: string): Promise<SiteModel> {
  const m: SiteModel = JSON.parse(text)
  const invalid = () => Error('Use an intact site model with the same Addis reference and spectral grid.')
  if (m?.schema !== 'aeth-site-pmf/1' || !run.version || m.reference !== run.version ||
      !Number.isInteger(m.start) || m.start < 0 || !Array.isArray(m.grid) || m.grid.length < .98 * run.grid.length ||
      !m.grid.every((v, i) => run.grid[m.start + i] === v)) throw invalid()
  checkSettings(m.options)
  const o = m.options
  if (!Array.isArray(m.profiles) || m.profiles.length !== Number(o.rank) ||
      m.profiles.some(h => !Array.isArray(h) || h.length !== m.grid.length || !h.every(v => Number.isFinite(v) && v >= 0)) ||
      !Array.isArray(m.se) || m.se.length !== m.grid.length || !m.se.every(v => Number.isFinite(v) && v > 0) ||
      !Array.isArray(m.used) || m.used.length < 2 * m.profiles.length || !m.used.every(id => typeof id === 'string' && id.startsWith(o.site + '-') && /^[A-Z]{4}-\d{4}$/.test(id)) ||
      new Set(m.used).size !== m.used.length || !Number.isInteger(m.screened) || m.screened < 0 ||
      !Array.isArray(m.blanks) || !m.blanks.every(id => typeof id === 'string' && /^(ZAPR|ETAD)-\d{4}-\d+$/.test(id)) ||
      !Array.isArray(m.trials) || m.trials.length !== Number(o.starts) || !Number.isInteger(m.best) || !m.trials[m.best] ||
      m.trials.some(t => !t || !Number.isFinite(t.objective) || !Number.isInteger(t.steps) || !Number.isInteger(t.seed) || typeof t.plateau !== 'boolean') ||
      m.digest !== await digest(m)) throw invalid()
  return m
}

export function predict(h: Float64Array[], coef: number[], j: number) {
  let v = 0
  for (let k = 0; k < coef.length; k++) v += h[k][j] * coef[k]
  return v
}

export function projection(h: Float64Array[], se: Float64Array) {
  const solve = coefficients(h, se)
  return (x: Float64Array, norm: number) => {
    const coef = solve(x)
    let err = 0
    for (let j = 0; j < x.length; j++) err += (x[j] - predict(h, coef, j)) ** 2
    return { coef, residual: Math.sqrt(err / norm) }
  }
}

export function overlap(s: Projection, model: SiteModel) {
  return { lo: Math.max(s.start, model.start), hi: Math.min(s.start + s.n, model.start + model.grid.length) }
}

/** Score both libraries with exactly the same channels and errors. Exclude the full early period,
 * including low-signal rows that influenced selection, and both models' training filters. */
export function compareSite(run: IdentifiedRun, model: SiteModel) {
  const { site, year } = model.options
  const used = new Set(model.used)
  const build = (lo: number, hi: number) => {
    const h = model.profiles.map(row => new Float64Array(row.slice(lo - model.start, hi - model.start)))
    const a = run.profiles.map(row => row.subarray(lo, hi))
    return run.errors.map(w => {
      const se = w.subarray(lo, hi)
      const project = projection(h, se), reference = projection(a, se)
      return (x: Float64Array, norm: number): Pair => {
        const addis = reference(x, norm), local = project(x, norm)
        return { addis: addis.residual, local: local.residual, addisCoef: addis.coef, localCoef: local.coef }
      }
    })
  }
  const solvers = new Map<string, ReturnType<typeof build>>()
  const pairs = new Map<string, Pair[]>()
  for (const [id, s] of run.byId) {
    if (s.ref || used.has(id) || (s.id.startsWith(site + '-') && s.date.slice(0, 4) <= year)) continue
    const { lo, hi } = overlap(s, model)
    if (hi - lo < .98 * run.grid.length) continue
    const x = s.x.subarray(lo - s.start, hi - s.start)
    let norm = 0
    for (let j = 0; j < x.length; j++) norm += x[j] * x[j]
    if (!norm) continue
    const key = lo + '/' + hi
    if (!solvers.has(key)) solvers.set(key, build(lo, hi))
    pairs.set(id, solvers.get(key)!.map(score => score(x, norm)))
  }
  return pairs
}
