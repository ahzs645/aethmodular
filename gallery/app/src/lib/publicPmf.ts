/**
 * The Addis PMF, and the scans of the other sites, rebuilt from the scans and contributions this gallery already
 * publishes, with no private file.
 *
 * The steps and their order are those of src/pmf/prepare.py and src/pmf/published.py: every raw scan of a site goes onto
 * that site's shared grid, AIRSpec (6/4) removes the baseline there, and at Addis the published amounts give the five
 * shapes by non-negative least squares. Other sites are then read onto the Addis grid. The baselines stored with the network spectra were fitted on each scan's own grid. They differ by up to
 * 6e-4 absorbance, which is enough to send a refit to another minimum, so they are not used here.
 */
import { airspecBaseline, SEG1, SEG2 } from './airspec/airspec.ts'
import { compareMass, type Replay } from './addisReplay.ts'
import { baseFilterId } from './filterId.ts'
import { coefficients, patterns, projector, type FixedRun, type Projection } from './fixedPmf.ts'
import type { FitResult, FitTask, Loss } from './pmf5/solver.ts'
import { fewBlanks, type SiteScan } from './publicScans.ts'
import { quantile } from './stats.ts'

export interface PublishedRow { id: string; ugm3: Record<string, number> }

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

/**
 * Baseline-corrected scans on the site's shared grid, ascending, over the range AIRSpec fits. The grid is that of the
 * first filter ID over the range every usable scan covers, whichever scans are `wanted`.
 */
export function correctScans(scans: SiteScan[], wanted: (s: SiteScan) => boolean = s => s.status === 'eligible' || s.status === 'blank',
  tick: (done: number) => void = () => {}) {
  const wavenumbers = (s: SiteScan) => Float64Array.from(s.y!, (_, i) => s.first + (s.last - s.first) * i / (s.total - 1))
  const shared = scans.filter(s => s.status === 'eligible' || s.status === 'blank' || s.reason === fewBlanks)
  if (!shared.length) throw Error('This site has no usable scan.')
  const ranges = shared.map(wavenumbers)
  const upper = Math.min(...ranges.map(w => w[0])), lower = Math.max(...ranges.map(w => w[w.length - 1]))
  const target = ranges[0].filter(w => w <= upper && w >= lower)
  const kept = Array.from(target.keys()).filter(i => target[i] >= SEG2[1] && target[i] <= SEG1[0]).reverse()
  const list = scans.filter(s => s.y && wanted(s))
  const corrected = list.map((scan, done) => {
    const y = onto(target, wavenumbers(scan), scan.y!), base = airspecBaseline(target, y).baseline
    const x = Float64Array.from(kept, j => y[j] - base[j])
    if (!x.every(Number.isFinite)) throw Error('The baseline of ' + scan.id + ' could not be fitted.')
    if (done % 10 === 0) tick(done / list.length)
    return { scan, x }
  })
  return { grid: Float64Array.from(kept, i => target[i]), corrected }
}

/** Read an ascending spectrum onto the part of the ascending model grid it covers. */
export function ontoModel(model: Float64Array, grid: Float64Array, x: Float64Array) {
  const start = model.findIndex(w => w >= grid[0])
  let end = model.length
  while (end > 0 && model[end - 1] > grid[grid.length - 1]) end--
  if (start < 0 || end - start < .99 * model.length) throw Error('A site covers too little of the model grid.')
  let i = 0
  return { start, n: end - start, x: model.slice(start, end).map(w => {
    while (i < grid.length - 2 && grid[i + 1] <= w) i++
    return x[i] + (x[i + 1] - x[i]) * (w - grid[i]) / (grid[i + 1] - grid[i])
  }) }
}

export type Model = Pick<FixedRun, 'grid' | 'profiles' | 'errors' | 'k'>

/** Every eligible filter of another site, scored with the Addis shapes as the study file scores it. */
export function buildPublicSite(model: Model, scans: SiteScan[]): { samples: Projection[]; pretoria?: FixedRun['pretoria'] } {
  const { grid, corrected } = correctScans(scans), project = projector(model)
  const samples = corrected.filter(c => c.scan.status === 'eligible').map(({ scan: { id, date, volume }, x }) => {
    const part = ontoModel(model.grid, grid, x)
    return { id, date, volume: volume!, ref: false, ...part, fits: project(part.start, part.x, volume!) }
  })
  if (!scans[0].id.startsWith('ZAPR-')) return { samples }
  // The study's Pretoria check weights by its last 13 field blanks.
  const blanks = corrected.filter(c => c.scan.status === 'blank').slice(-13)
  const rows = blanks.map(c => ontoModel(model.grid, grid, c.x))
  const ids = blanks.map(c => c.scan.id)
  return { samples, pretoria: { blanks: ids, start: rows[0].start,
    se: Array.from(standardError(new Map(rows.map((r, i) => [ids[i], r.x])), ids)) } }
}

export function buildPublicRun(scans: SiteScan[], published: PublishedRow[], tick: (done: number) => void = () => {}): PublicRun {
  const { grid: full, corrected } = correctScans(scans, undefined, tick)
  const modeled = Array.from(full.keys()).filter(i => windows.some(([lo, hi]) => full[i] >= lo && full[i] <= hi))
  const grid = Float64Array.from(modeled, i => full[i])
  const archive = new Map(published.map(r => [r.id, r]))
  const inventory = { eligible: 0, excluded: 0, blank: 0, held: 0 }
  for (const s of scans) inventory[s.status]++
  const blankScans = new Map<string, Float64Array>(), samples: Omit<Projection, 'fits'>[] = []
  for (const { scan: { id, status, date, volume }, x: spectrum } of corrected) {
    const x = Float64Array.from(modeled, i => spectrum[i])
    if (status === 'blank') blankScans.set(id, x)
    else samples.push({ id, date, volume: volume!, ref: archive.has(baseFilterId(id)), start: 0, n: x.length, x })
  }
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
  const project = projector({ grid, profiles, errors, k })
  const byId = new Map(samples.map(s => [baseFilterId(s.id), { ...s, fits: project(0, s.x, s.volume) }]))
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
