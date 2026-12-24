/** The model, scans and contributions stay in the browser. Only physical ids join the gallery. */
import { baseFilterId } from './filterId.ts'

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
export interface Fit { coef: number[]; mass: number[]; total: number; residual: number | null }
export interface Projection extends Sample { x: Float64Array; fits: Fit[] }
export interface FixedRun {
  grid: Float64Array
  profiles: Float64Array[]
  errors: Float64Array[]
  weights: Weight[]
  byId: Map<string, Projection>
}
export const maxPackBytes = 256 * 1024 * 1024
const positive = (v: number) => Number.isFinite(v) && v > 0
// The reference quantile can land exactly on a reference scan. Allow roundoff in the last digits.
export const within = (fit: Fit, limit: number) => fit.residual !== null && fit.residual <= limit + 1e-12

/** Pivoted Gauss-Jordan elimination for a principal submatrix of the five-profile Gram matrix. */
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

/** Precompute once per weighting and grid. The NNLS optimum lies on one of the 31
 * nonempty active sets, or at zero. On each face the reduction in weighted SSE is gᵀrhs. */
export function makeSolver(h: Float64Array[], se: Float64Array, k: number[]) {
  const weighted = h.map(row => row.map((x, i) => x / (se[i] * se[i])))
  const gram = weighted.map(row => h.map(other => dot(row, other)))
  const faces = Array.from({ length: 31 }, (_, i) => {
    const ids = [0, 1, 2, 3, 4].filter(j => (31 - i) & (1 << j))
    return { ids, inv: inverse(ids.map(j => ids.map(l => gram[j][l]))) }
  })
  return (x: Float64Array, volume: number): Fit => {
    const rhs = weighted.map(row => dot(row, x))
    let best = 0, coef = [0, 0, 0, 0, 0]
    for (const { ids, inv } of faces) {
      const trial = [0, 0, 0, 0, 0]
      let gain = 0
      for (let i = 0; i < ids.length; i++) {
        let v = 0
        for (let j = 0; j < ids.length; j++) v += inv[i][j] * rhs[ids[j]]
        if (!Number.isFinite(v)) throw Error('Invalid PMF coefficients')
        if (v < 0) { gain = -1; break }
        trial[ids[i]] = v
        gain += v * rhs[ids[i]]
      }
      if (gain > best) {
        coef = trial
        best = gain
        if (ids.length === 5) break
      }
    }
    let err = 0
    for (let j = 0; j < x.length; j++) {
      let y = 0
      for (let i = 0; i < 5; i++) y += coef[i] * h[i][j]
      err += (x[j] - y) ** 2
    }
    const norm = dot(x, x)
    const mass = coef.map((c, i) => c * k[i] / volume)
    const total = mass.reduce((a, b) => a + b, 0)
    if (![err, norm, total].every(Number.isFinite)) throw Error('Invalid PMF spectrum or mass')
    return { coef, mass, total, residual: norm > 0 ? Math.sqrt(err / norm) : null }
  }
}

export function projectPack(buffer: ArrayBuffer): FixedRun {
  const invalid = () => Error('Invalid PMF file. Choose a private gallery bundle from src.pmf.gallery.')
  if (buffer.byteLength < 8 || buffer.byteLength > maxPackBytes) throw invalid()
  const len = new DataView(buffer).getUint32(0, true)
  if (!len || len > Math.min(buffer.byteLength - 4, 8 * 1024 * 1024)) throw invalid()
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
  const solvers = new Map<string, ReturnType<typeof makeSolver>[]>()
  const byId = new Map<string, Projection>()
  for (const sample of samples) {
    const { id, date, volume, ref, start, n } = sample
    if (typeof id !== 'string' || !/^[A-Z]{4}-\d{4}(-\d+)?$/.test(id) ||
        !/^\d{4}-\d{2}-\d{2}$/.test(date) || !positive(volume) || typeof ref !== 'boolean' ||
        !Number.isInteger(start) || start < 0 || !Number.isInteger(n) || n < .99 * m ||
        start + n > m || byId.has(baseFilterId(id))) throw invalid()
    const x = read(n)
    if (!x.every(Number.isFinite)) throw invalid()
    const key = `${start}/${n}`
    let solve = solvers.get(key)
    if (!solve) {
      if (solvers.size >= 64) throw invalid()
      const section = (a: Float64Array) => a.subarray(start, start + n)
      solve = errors.map(e => makeSolver(profiles.map(section), section(e), k))
      solvers.set(key, solve)
    }
    byId.set(baseFilterId(id), { id, date, volume, ref, start, n, x, fits: solve.map(f => f(x, volume)) })
  }
  if (offset !== buffer.byteLength) throw invalid()
  return { grid, profiles, weights, errors, byId }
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
