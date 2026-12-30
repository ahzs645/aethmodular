/**
 * What a spectrum is made of. Every Addis spectrum is written as the sum of five measured amounts on the filter, each
 * times one shape; the shapes are whatever fits all filters best. Nothing but the filter chemistry goes in, so a shape
 * that looks like a known substance is a result. research/ftir_hips_chem/scripts/spectral_methods.py is the same sum in
 * Python, with its score on months it had not seen.
 */
import type { AddisFilter, Spectra } from './everyFilter.ts'

export const ingredients = [
  { key: 'Sulfate', label: 'Ammonium sulfate', color: '#2f7fc1', about: 'Measured sulfate, counted as ammonium sulfate' },
  { key: 'Dust', label: 'Dust', color: '#c98a1b', about: 'From measured silicon, aluminum, iron, calcium and titanium' },
  { key: 'Potassium', label: 'Goes with potassium', color: '#d889c4', about: 'Not potassium itself, which has no bands here, but whatever rises and falls with it' },
  { key: 'Black carbon', label: 'Goes with black carbon', color: '#4a525d', about: 'Whatever rises and falls with HIPS black carbon' },
  { key: 'Rest', label: 'Other mass, mostly organic', color: '#3aa877', about: 'Weighed PM2.5 less sulfate, dust and black carbon' },
] as const
const soil: [string, number][] = [['Aluminum', 2.2], ['Silicon', 2.49], ['Calcium (element)', 1.63], ['Iron', 2.42], ['Titanium', 1.94]]

/** µg of each ingredient on one filter, or null when something it needs was not measured. */
export function amounts(f: Pick<AddisFilter, 'row'>): number[] | null {
  const get = (k: string) => { const v = f.row?.[k]; return typeof v === 'number' && Number.isFinite(v) ? v : NaN }
  const sulfate = 1.375 * get('Sulfate'), dust = soil.reduce((s, [k, w]) => s + w * get(k), 0), k = get('Potassium'), bc = get('HIPS BC')
  const out = [sulfate, dust, k, bc, get('PM2.5 mass') - sulfate - dust - bc].map(v => Math.max(0, v) * get('Sampled volume'))
  return out.every(Number.isFinite) ? out : null
}

/** Solve a small linear system by elimination with pivoting; null when it is singular. */
function solve(a: number[][], b: number[]) {
  const n = b.length, m = a.map((r, i) => [...r, b[i]])
  for (let c = 0; c < n; c++) {
    let p = c
    for (let r = c + 1; r < n; r++) if (Math.abs(m[r][c]) > Math.abs(m[p][c])) p = r
    if (Math.abs(m[p][c]) < 1e-300) return null
    ;[m[c], m[p]] = [m[p], m[c]]
    for (let r = 0; r < n; r++) if (r !== c) { const f = m[r][c] / m[c][c]; for (let k = c; k <= n; k++) m[r][k] -= f * m[c][k] }
  }
  return m.map((r, i) => r[n] / r[i])
}
/** Least squares with no weight below zero, from the normal equations. Tries every set of parts, so it is exact; keep `n` small. */
export function nonNegative(gram: number[][], cross: number[]) {
  const n = cross.length
  let best = Array<number>(n).fill(0), least = 0
  for (let set = 1; set < 1 << n; set++) {
    const on = cross.map((_, i) => i).filter(i => set & 1 << i), w = solve(on.map(i => on.map(j => gram[i][j])), on.map(i => cross[i]))
    if (!w || w.some(v => v < 0)) continue
    // the squared error, less the part every set shares
    const error = -w.reduce((s, v, i) => s + v * cross[on[i]], 0)
    if (error < least) { least = error; best = best.map(() => 0); on.forEach((i, k) => { best[i] = w[k] }) }
  }
  return best
}
const dot = (a: ArrayLike<number>, b: ArrayLike<number>) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s }

export interface Made {
  /** absorbance per µg of each ingredient, in the bins of the spectra */
  shapes: Float64Array[]
  filters: { f: AddisFilter; /** µg on the filter */ load: number[]; /** mean height each ingredient adds to the spectrum */ part: number[] }[]
  /** the same split of each PMF factor's shape, as shares of its infrared signal */
  factors: number[][]
}
export function takeApart(data: Pick<Spectra, 'wn' | 'factors' | 'filters'>): Made {
  const list = data.filters.flatMap(f => { const load = amounts(f); return load ? [{ f, load }] : [] }), n = ingredients.length
  const columns = ingredients.map((_, k) => list.map(d => d.load[k])), gram = columns.map(a => columns.map(b => dot(a, b)))
  const shapes = ingredients.map(() => new Float64Array(data.wn.length))
  data.wn.forEach((_, i) => {
    const y = list.map(d => d.f.shape[i] * d.f.height)
    nonNegative(gram, columns.map(c => dot(c, y))).forEach((v, k) => { shapes[k][i] = v })
  })
  const mean = shapes.map(s => s.reduce((a, b) => a + b, 0) / s.length), own = shapes.map(a => shapes.map(b => dot(a, b)))
  const factors = data.factors.map(p => {
    const w = nonNegative(own, shapes.map(s => dot(s, p))), part = w.map((v, k) => v * mean[k]), all = part.reduce((a, b) => a + b, 0)
    return part.map(v => v / all)
  })
  return { shapes, factors, filters: list.map(d => ({ ...d, part: Array.from({ length: n }, (_, k) => d.load[k] * mean[k]) })) }
}
