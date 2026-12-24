/**
 * The Addis PMF rebuilt from the scans and contributions this gallery already publishes, with no private file.
 *
 * The steps and their order are those of src/pmf/prepare.py and src/pmf/published.py: every raw scan goes onto one
 * shared grid, AIRSpec (6/4) removes the baseline there, and the published amounts give the five shapes by non-negative
 * least squares. The baselines stored with the network spectra were fitted on each scan's own grid. They differ by up to
 * 6e-4 absorbance, which is enough to send a refit to another minimum, so they are not used here.
 */
import { airspecBaseline } from './airspec/airspec.ts'
import { compareMass, type Replay } from './addisReplay.ts'
import { baseFilterId } from './filterId.ts'
import { coefficients, makeSolver, patterns, type FixedRun, type Projection } from './fixedPmf.ts'
import type { FitResult, FitTask, Loss } from './pmf5/solver.ts'
import { quantile } from './stats.ts'

export interface RawScan { id: string; type: string; date: string; volume: number | null; first: number; last: number; y: Float64Array }
export interface PublishedRow { id: string; ugm3: Record<string, number> }

/** Checked by hand in the study: a flat archived scan, and one that spans a hole in the laboratory record. */
const excluded = new Set(['ETAD-0037', 'ETAD-0158'])
const windows = [[2500, 4000], [1520, 2300]]
const blanks = (numbers: string) => numbers.split(' ').map(n => 'ETAD-' + n + '-7')
/** The blanks assumed for the recovered library: the 12 that start with the 2023 samples. */
const assumed = blanks('0039 0047 0055 0063 0071 0079 0087 0095 0103 0111 0119 0127')

/** The fit nearest to the published amounts under each loss, from the search over all 50,388 sets of 12 blanks. */
export const recipes: { method: Loss; index: number; seed: number; push: number; confirmed: number; candidates: number; blanks: string[] }[] = [
  { method: 'robust_wide', index: 43989, seed: 1, push: -0.0005, confirmed: 2927, candidates: 3737,
    blanks: blanks('0023 0063 0071 0079 0095 0111 0119 0135 0143 0151 0159 0167') },
  { method: 'standard', index: 39913, seed: 10, push: -0.001, confirmed: 439, candidates: 617,
    blanks: blanks('0023 0047 0055 0063 0071 0079 0087 0095 0111 0135 0143 0151') },
  { method: 'robust', index: 48637, seed: 1, push: -0.0005, confirmed: 10, candidates: 28,
    blanks: blanks('0047 0055 0063 0071 0079 0087 0095 0103 0143 0151 0159 0167') },
]

/** Linear interpolation of a descending trace onto descending points inside its range. */
function onto(target: Float64Array, wn: Float64Array, y: Float64Array) {
  let i = 0
  return target.map(w => {
    while (i < wn.length - 2 && wn[i + 1] >= w) i++
    return y[i] + (y[i + 1] - y[i]) * (w - wn[i]) / (wn[i + 1] - wn[i])
  })
}

export type PublicRun = FixedRun & { inventory: NonNullable<Replay['inventory']>; blankScans: Map<string, Float64Array> }

const standardError = (scans: Map<string, Float64Array>, ids: string[]) => {
  const rows = ids.map(id => {
    const row = scans.get(id)
    if (!row) throw Error('Field blank ' + id + ' is missing from the public scans.')
    return row
  })
  return rows[0].map((_, j) => {
    const mean = rows.reduce((s, r) => s + r[j], 0) / rows.length
    return Math.sqrt(rows.reduce((s, r) => s + (r[j] - mean) ** 2, 0) / (rows.length - 1) / rows.length)
  })
}

/** The published amounts of a filter in the order of `patterns`. */
const amounts = (row: PublishedRow) => patterns.map(name => row.ugm3[name])

export function buildPublicRun(scans: RawScan[], published: PublishedRow[], tick: (done: number) => void = () => {}): PublicRun {
  const wavenumbers = scans.map(s => Float64Array.from(s.y, (_, i) => s.first + (s.last - s.first) * i / (s.y.length - 1)))
  const sorted = scans.map((_, i) => i).sort((a, b) => scans[a].id < scans[b].id ? -1 : 1)
  const upper = Math.min(...scans.map(s => s.first)), lower = Math.max(...wavenumbers.map(w => w[w.length - 1]))
  const target = wavenumbers[sorted[0]].filter(w => w <= upper && w >= lower)
  const kept = Array.from(target.keys()).filter(i => windows.some(([lo, hi]) => target[i] >= lo && target[i] <= hi)).reverse()
  const grid = Float64Array.from(kept, i => target[i])
  const archive = new Map(published.map(r => [r.id, r]))
  const inventory = { eligible: 0, excluded: 0, blank: 0, held: 0 }
  const blankScans = new Map<string, Float64Array>(), samples: Omit<Projection, 'fits'>[] = []
  sorted.forEach((i, done) => {
    const s = scans[i], id = baseFilterId(s.id)
    const status = s.type === 'FB' ? 'blank' : s.type !== 'PM2.5' || excluded.has(id) ? 'excluded' : !s.date || !s.volume ? 'held' : 'eligible'
    inventory[status]++
    if (status !== 'blank' && status !== 'eligible') return
    const y = onto(target, wavenumbers[i], s.y), base = airspecBaseline(target, y).baseline
    const x = Float64Array.from(kept, j => y[j] - base[j])
    if (!x.every(Number.isFinite)) throw Error('The baseline of ' + s.id + ' could not be fitted.')
    if (status === 'blank') blankScans.set(s.id, x)
    else samples.push({ id: s.id, date: s.date, volume: s.volume!, ref: archive.has(id), start: 0, n: x.length, x })
    if (done % 10 === 0) tick(done / scans.length)
  })
  const training = samples.filter(s => s.ref)
  if (training.length < 50) throw Error('Too few published filters have a public scan.')
  // Amounts in µg on the filter, so a shape is absorbance per µg of organic matter and the mass coefficients are one.
  const loads = patterns.map((_, k) => Float64Array.from(training, s => amounts(archive.get(baseFilterId(s.id))!)[k] * s.volume))
  const solve = coefficients(loads, new Float64Array(training.length).fill(1))
  const profiles = patterns.map(() => new Float64Array(grid.length)), column = new Float64Array(training.length)
  for (let j = 0; j < grid.length; j++) {
    training.forEach((s, i) => { column[i] = s.x[j] })
    solve(column).forEach((v, k) => { profiles[k][j] = v })
  }
  const lists = [assumed, recipes[0].blanks], k = patterns.map(() => 1)
  const errors = lists.map(ids => standardError(blankScans, ids))
  const solvers = errors.map(e => makeSolver(profiles, e, k, grid))
  const byId = new Map(samples.map(s => [baseFilterId(s.id), { ...s, fits: solvers.map(f => f(s.x, s.volume)) }]))
  const weights = lists.map((ids, mode) => ({ blanks: ids,
    limit: quantile(training.map(s => byId.get(baseFilterId(s.id))!.fits[mode].residual!), .95) }))
  return { grid, profiles, errors, k, weights, byId, inventory, blankScans }
}

/** The filters of the published archive, in its order, as the refits take them. */
function training(run: PublicRun, published: PublishedRow[]) {
  const rows = published.filter(r => run.byId.get(r.id)?.ref)
  return { rows, samples: rows.map(r => run.byId.get(r.id)!) }
}

export function refitTasks(run: PublicRun, published: PublishedRow[]): FitTask[] {
  const { samples } = training(run, published), m = run.grid.length
  const x = new Float64Array(samples.length * m)
  samples.forEach((s, i) => x.set(s.x, i * m))
  return recipes.map(r => ({ x, se: standardError(run.blankScans, r.blanks), loss: r.method, seed: r.seed, push: r.push }))
}

function permutations(v: number[]): number[][] {
  return v.length ? v.flatMap((x, i) => permutations(v.filter((_, j) => j !== i)).map(rest => [x, ...rest])) : [[]]
}

/** Put each refit's factors in the published order, scale them to organic matter and compare them with the paper. */
export function assembleReplay(run: PublicRun, published: PublishedRow[], results: FitResult[]): Replay {
  const { rows, samples } = training(run, published)
  const archived = rows.map(amounts), volume = samples.map(s => s.volume)
  const cosine = (a: ArrayLike<number>, b: ArrayLike<number>) => {
    let ab = 0, aa = 0, bb = 0
    for (let j = 0; j < a.length; j++) { ab += a[j] * b[j]; aa += a[j] ** 2; bb += b[j] ** 2 }
    return ab / Math.sqrt(aa * bb) || 0
  }
  const total = Float64Array.from(archived, (row, i) => row.reduce((a, b) => a + b, 0) * volume[i])
  const fits = results.map((fit, i) => {
    const similar = run.profiles.map(p => fit.h.map(h => cosine(p, h)))
    const score = (order: number[]) => order.reduce((s, column, row) => s + similar[row][column], 0)
    const order = permutations(patterns.map((_, k) => k)).reduce((best, p) => score(p) > score(best) ? p : best)
    const columns = order.map(k => Float64Array.from(fit.g, row => row[k]))
    const k = coefficients(columns, new Float64Array(rows.length).fill(1))(total)
    const joint = rows.map((_, r) => columns.map((c, f) => c[r] * k[f] / volume[r]))
    return { ...recipes[i], steps: fit.steps, k, joint, profiles: order.map(c => fit.h[c]),
      misfit: compareMass(archived, joint).misfit, cosine: Math.min(...order.map((column, row) => similar[row][column])) }
  })
  return { schema: 'aeth-addis-replay/1', ids: rows.map(r => r.id), inventory: run.inventory, archived, volume, fits }
}
