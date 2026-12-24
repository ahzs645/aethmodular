/** The model, scans and contributions stay in the browser. Only physical ids join the gallery. */
import { baseFilterId } from './filterId.ts'
import { sha256 } from './sha256.ts'

export const patterns = ['Sea Salt Mixed', 'Wood Burning', 'Charcoal', 'Polluted Marine', 'Fossil Fuel Combustion']
export const residualField = 'Residual (fixed PMF)'
export const totalField = 'Organic matter (fixed PMF)'
export const qualityField = 'Within limit (fixed PMF)'
export const massFields = patterns.map(s => `${s} (fixed PMF)`)
export const shareFields = patterns.map(s => `${s} share (fixed PMF)`)
const fields = [residualField, totalField, qualityField, ...massFields, ...shareFields]
const units = Object.fromEntries(fields.map(f => [f, f === qualityField ? '' : f === residualField || shareFields.includes(f) ? 'share' : 'ug/m3']))

interface Sample { id: string; date: string; volume: number; ref: boolean; start: number; n: number }
interface Weight { blanks: string[]; limit: number }
export interface Fit { bandShares?: (number | null)[]; coef: number[]; mass: number[]; total: number; residual: number | null }
export interface Projection extends Sample { x: Float64Array; fits: Fit[] }
export interface FixedRun {
  k: number[]
  grid: Float64Array
  profiles: Float64Array[]
  errors: Float64Array[]
  weights: Weight[]
  siteModel?: string
  networkModel?: string
  temporal?: string[]
  archive?: import('./pmfArchive.ts').Archive
  replay?: string
  pretoria?: { blanks: string[]; start: number; se: number[] }
  byId: Map<string, Projection>
}
export const maxPackBytes = 256 * 1024 * 1024
const positive = (v: number) => Number.isFinite(v) && v > 0
// The reference quantile can land exactly on a reference scan. Allow roundoff in the last digits.
export const withinLimit = (residual: number | null, limit: number) => residual !== null && residual <= limit + 1e-12
export const within = (fit: Fit, limit: number) => withinLimit(fit.residual, limit)

/** Pivoted Gauss-Jordan elimination for a principal submatrix of the profile Gram matrix. */
function inverse(a: number[][]) {
  const n = a.length
  const m = a.map((row, i) => [...row, ...row.map((_, j) => Number(i === j))])
  for (let j = 0; j < n; j++) {
    let p = j
    for (let i = j + 1; i < n; i++) if (Math.abs(m[i][j]) > Math.abs(m[p][j])) p = i
    ;[m[j], m[p]] = [m[p], m[j]]
    const d = m[j][j]
    if (!Number.isFinite(d) || Math.abs(d) < 1e-16) throw Error('Degenerate PMF profiles')
    for (let k = j; k < 2 * n; k++) m[j][k] /= d
    for (let i = 0; i < n; i++) if (i !== j) {
      const scale = m[i][j]
      for (let k = j; k < 2 * n; k++) m[i][k] -= scale * m[j][k]
    }
  }
  return m.map(row => row.slice(n))
}

function dot(a: Float64Array, b: Float64Array) {
  let result = 0
  for (let i = 0; i < a.length; i++) result += a[i] * b[i]
  return result
}

/** Precompute all active faces once per grid and weighting (at most 127 for seven factors).
 * A feasible unconstrained solution is optimal. Otherwise compare the reduction in SSE on each face. */
export function coefficients(h: Float64Array[], se: Float64Array) {
  const rank = h.length
  if (rank < 1 || rank > 7 || !se.every(positive) || h.some(row => row.length !== se.length)) throw Error('Invalid factor grid')
  const weighted = h.map(row => row.map((x, i) => x / (se[i] * se[i])))
  const gram = weighted.map(row => h.map(other => dot(row, other)))
  const mask = (1 << rank) - 1
  const faces = Array.from({ length: mask }, (_, i) => {
    const ids = h.map((_, j) => j).filter(j => (mask - i) & (1 << j))
    return { ids, inv: inverse(ids.map(j => ids.map(l => gram[j][l]))) }
  })
  const trial = new Float64Array(rank)
  return (x: Float64Array) => {
    const rhs = weighted.map(row => dot(row, x))
    let best = 0
    const coef = Array<number>(rank).fill(0)
    for (const { ids, inv } of faces) {
      let gain = 0
      for (let i = 0; i < ids.length; i++) {
        let v = 0
        for (let j = 0; j < ids.length; j++) v += inv[i][j] * rhs[ids[j]]
        if (!Number.isFinite(v)) throw Error('Invalid PMF coefficients')
        if (v < 0) { gain = -1; break }
        trial[i] = v
        gain += v * rhs[ids[i]]
      }
      if (gain > best) {
        coef.fill(0)
        for (let i = 0; i < ids.length; i++) coef[ids[i]] = trial[i]
        best = gain
        if (ids.length === rank) break
      }
    }
    return coef
  }
}

/** The worker accumulates band errors while it has the residual in hand.
 * Compute band boundaries once per slice instead of testing four windows per channel. */
function residuals(h: Float64Array[], grid?: Float64Array) {
  const regions = grid?.length ? bands.map(b => {
    const [hi, lo] = windows[b]
    if (grid[0] > lo || grid[grid.length - 1] < hi) return null
    let start = 0
    while (grid[start] < lo) start++
    let end = start
    while (end < grid.length && grid[end] <= hi) end++
    return { start, end }
  }) : undefined
  const squared = new Float64Array(h[0].length)
  return (x: Float64Array, coef: number[]) => {
    let err = 0, norm = 0
    for (let j = 0; j < x.length; j++) {
      let y = 0
      for (let i = 0; i < h.length; i++) y += coef[i] * h[i][j]
      squared[j] = (x[j] - y) ** 2
      err += squared[j]
      norm += x[j] * x[j]
    }
    const bandShares = regions?.map(range => {
      if (!range || !err) return null
      let sum = 0
      for (let j = range.start; j < range.end; j++) sum += squared[j]
      return sum / err
    })
    return { err, norm, bandShares }
  }
}

export function makeSolver(h: Float64Array[], se: Float64Array, k: number[], grid?: Float64Array) {
  const solve = coefficients(h, se)
  const metrics = residuals(h, grid)
  return (x: Float64Array, volume: number): Fit => {
    const coef = solve(x)
    const { err, norm, bandShares } = metrics(x, coef)
    const mass = coef.map((c, i) => c * k[i] / volume)
    const total = mass.reduce((a, b) => a + b, 0)
    if (![err, norm, total].every(Number.isFinite)) throw Error('Invalid PMF spectrum or mass')
    return { coef, mass, total, bandShares, residual: norm > 0 ? Math.sqrt(err / norm) : null }
  }
}

/** Score spectra that cover part of the model grid. Each span is solved once and reused. */
export function projector({ grid, profiles, errors, k }: Pick<FixedRun, 'grid' | 'profiles' | 'errors' | 'k'>) {
  const solvers = new Map<string, ReturnType<typeof makeSolver>[]>()
  return (start: number, x: Float64Array, volume: number) => {
    const key = `${start}/${x.length}`
    let solve = solvers.get(key)
    if (!solve) {
      if (solvers.size >= 64) throw Error('Too many different grids.')
      const section = (a: Float64Array) => a.subarray(start, start + x.length)
      solve = errors.map(e => makeSolver(profiles.map(section), section(e), k, section(grid)))
      solvers.set(key, solve)
    }
    return solve.map(f => f(x, volume))
  }
}

export function projectPack(buffer: ArrayBuffer): FixedRun {
  const invalid = () => Error('Invalid PMF file. Choose a private gallery bundle from src.pmf.gallery.')
  if (buffer.byteLength < 8 || buffer.byteLength > maxPackBytes) throw invalid()
  const len = new DataView(buffer).getUint32(0, true)
  if (!len || len > Math.min(buffer.byteLength - 4, 16 * 1024 * 1024)) throw invalid()
  const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 4, len)))
  const { channels: m, k, weights, samples } = header as {
    channels: number; k: number[]; weights: Weight[]; samples: Sample[]
  }
  if (header.schema !== 'aeth-fixed-pmf/1' || !Number.isInteger(m) || m < 5 || m > 16384 ||
      !Array.isArray(k) || k.length !== 5 || !k.every(positive) ||
      !Array.isArray(samples) || !samples.length || !Array.isArray(weights) || weights.length !== 2 ||
      !weights.every(w => positive(w.limit) && Array.isArray(w.blanks) && w.blanks.length >= 2 &&
        w.blanks.every(id => /^ETAD-\d{4}-\d+$/.test(id)))) throw invalid()
  let offset = Math.ceil((4 + len) / 8) * 8
  function read(n: number) {
    if (offset + 8 * n > buffer.byteLength) throw invalid()
    const a = new Float64Array(buffer, offset, n)
    offset += 8 * n
    return a
  }
  const grid = read(m), profiles = patterns.map(() => read(m)), errors = weights.map(() => read(m))
  if (!grid.every((v, i) => positive(v) && (!i || v > grid[i - 1])) ||
      !profiles.every(h => h.every(v => Number.isFinite(v) && v >= 0)) ||
      !errors.every(a => a.every(positive))) throw invalid()
  const pretoria: FixedRun['pretoria'] = header.pretoria
  if (pretoria !== undefined && (!pretoria || !Number.isInteger(pretoria.start) || pretoria.start < 0 ||
      !Array.isArray(pretoria.se) || pretoria.se.length < .99 * m || pretoria.se.length + pretoria.start > m ||
      !pretoria.se.every(positive) || !Array.isArray(pretoria.blanks) || pretoria.blanks.length !== 13 ||
      new Set(pretoria.blanks).size !== 13 || !pretoria.blanks.every(id => /^ZAPR-\d{4}-\d+$/.test(id)))) throw invalid()
  const project = projector({ grid, profiles, errors, k })
  const byId = new Map<string, Projection>()
  for (const sample of samples) {
    const { id, date, volume, ref, start, n } = sample
    if (typeof id !== 'string' || !/^[A-Z]{4}-\d{4}(-\d+)?$/.test(id) ||
        !/^\d{4}-\d{2}-\d{2}$/.test(date) || !positive(volume) || typeof ref !== 'boolean' ||
        !Number.isInteger(start) || start < 0 || !Number.isInteger(n) || n < .99 * m ||
        start + n > m || byId.has(baseFilterId(id))) throw invalid()
    const x = read(n)
    for (let i = 0; i < x.length; i++) if (!Number.isFinite(x[i])) throw invalid()
    byId.set(baseFilterId(id), { id, date, volume, ref, start, n, x, fits: project(start, x, volume) })
  }
  const appendix = header.windowArchive
  if (appendix !== undefined && (!header.temporal?.length || typeof appendix?.index !== 'string' ||
      typeof appendix.digest !== 'string' || buffer.byteLength <= offset || buffer.byteLength % 8)) throw invalid()
  if (!appendix && offset !== buffer.byteLength) throw invalid()
  const archive = appendix && { index: appendix.index, digest: appendix.digest, bytes: new Uint8Array(buffer, offset) }
  const siteModel = header.siteModel
  if (siteModel !== undefined && (typeof siteModel !== 'string' || siteModel.length > 4 * 1024 * 1024)) throw invalid()
  const networkModel = header.networkModel
  if (networkModel !== undefined && (typeof networkModel !== 'string' || networkModel.length > 12 * 1024 * 1024)) throw invalid()
  const { temporal, replay } = header
  if (temporal !== undefined && (!Array.isArray(temporal) || temporal.length > 8 || temporal.some(v => typeof v !== 'string'))) throw invalid()
  if (replay !== undefined && (typeof replay !== 'string' || replay.length > 2 * 1024 * 1024)) throw invalid()
  return { grid, profiles, weights, errors, k, byId, pretoria, siteModel, networkModel, temporal, archive, replay }
}

export function fixedFields(run: FixedRun, mode: number, limit: number) {
  const rows: Record<string, (number | null)[]> = {}
  for (const [id, sample] of run.byId) {
    const fit = sample.fits[mode]
    rows[id] = [fit.residual, fit.total, fit.residual === null ? null : Number(within(fit, limit)),
      ...fit.mass, ...fit.mass.map(v => fit.total ? v / fit.total : null)]
  }
  return { group: 'Fixed PMF · Addis patterns', fields, field_units: units, rows }
}

/** Integrate the full profile before zooming. Do not integrate across the missing CO₂ window. */
export function profileArea(grid: Float64Array, h: Float64Array) {
  let area = 0
  for (let i = 1; i < grid.length; i++) {
    const width = grid[i] - grid[i - 1]
    if (width <= 10) area += width * (h[i] + h[i - 1]) / 2
  }
  return area
}

export const qualityRules = ['Reference', 'Alternative', 'Own limit', 'Custom'] as const
export type QualityRule = typeof qualityRules[number]
export function qualityLimit(weights: Weight[], mode: number, rule: QualityRule, percent: number) {
  if (rule === 'Custom') return percent / 100
  return weights[rule === 'Own limit' ? mode : Number(rule === 'Alternative')].limit
}

/**
 * The Follow weights switch. On takes the cutoff calibrated for the chosen weighting and remembers a Custom limit;
 * off goes back to that Custom limit, else to the named cutoff of the weighting in use.
 */
export function followWeights(on: boolean, rule: QualityRule, kept: string, mode: number): { rule: QualityRule; kept: string } {
  if (on) return { rule: 'Own limit', kept: rule === 'Custom' ? 'Custom' : '' }
  return { rule: kept === 'Custom' ? 'Custom' : mode ? 'Alternative' : 'Reference', kept: '' }
}

export type IdentifiedRun = FixedRun & { version: string; alternative: string }

/** The second blank list when it is the one whose joint fit came nearest to the published amounts. */
export const closestMatch = 'Closest match'
/** What a download calls the active weighting: the label, with the blank set it stands for. */
export const weightingId = (run: IdentifiedRun, mode: number) =>
  !mode ? 'Reference' : run.alternative === closestMatch ? closestMatch + ' (blank set 43,989)' : run.alternative

/** The model identifier excludes the sample batch. Only a known blank list gets the closest-match label. */
export async function identifyRun(run: FixedRun): Promise<IdentifiedRun> {
  if (!globalThis.crypto?.subtle) return { ...run, version: '', alternative: 'Alternative' }
  const lists = run.weights.map(w => [...w.blanks].sort().join(','))
  const version = await sha256([JSON.stringify([patterns, run.k, lists, run.weights.map(w => w.limit)]),
    ...[run.grid, ...run.profiles, ...run.errors].map(a => a.slice().buffer)])
  const best = await sha256([lists[1]]) === '091402a0c0255d11c79643f91c0487d4b06a3a7ba5af2be71ea6eefe8cd1d782'
  return { ...run, version, alternative: best ? closestMatch : 'Alternative' }
}

export function auditFits(samples: Projection[], mode: number, limit: number) {
  let count = 0, gained = 0, lost = 0, undefinedCount = 0
  const changed: Projection[] = []
  for (const sample of samples) {
    const fit = sample.fits[mode]
    if (fit.residual === null) { undefinedCount++; continue }
    const pass = within(fit, limit)
    if (pass) count++
    if (pass !== within(sample.fits[1 - mode], limit)) {
      if (pass) gained++
      else lost++
      changed.push(sample)
    }
  }
  return { count, gained, lost, changed, undefinedCount, n: samples.length,
    rate: samples.length ? count / samples.length : null }
}

export const windows: Record<string, [number, number]> = {
  'Full spectrum': [4000, 1520], 'O–H': [3500, 3050], 'C–H': [3000, 2800], 'C=O': [1780, 1650], Aromatic: [1620, 1580],
}

export const bands = Object.keys(windows).filter(key => key !== 'Full spectrum')

/** Each entry is the fraction of the scan's unweighted squared error inside that band.
 * The bands don't exhaust the observed grid. A perfect fit has no error to distribute. */
export function bandErrors(run: FixedRun, sample: Projection, mode: number) {
  const { start, x, fits } = sample
  const fit = fits[mode]
  if (fit.bandShares) return fit.bandShares
  const section = (a: Float64Array) => a.slice(start, start + x.length)
  return residuals(run.profiles.map(section), section(run.grid))(x, fit.coef).bandShares!
}
