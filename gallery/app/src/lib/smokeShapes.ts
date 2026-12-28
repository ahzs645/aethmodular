import { coefficients } from './fixedPmf.ts'

/** Laboratory smoke spectra, each with its peak at 1000: gallery/data/export_smoke_references.py */
export type SmokeReferences = { grid: number[]; smokes: { label: string; runs: { name: string; y: number[] }[] }[] }
export type SmokeScore = { label: string; runs: { name: string; cosine: number[]; mix: number[] }[]; cosine: number[]; mix: number[]; y: number[] }

export const loadSmokeReferences = async (): Promise<SmokeReferences> => (await import('./smokeReferences.json')).default as SmokeReferences

const norm = (a: ArrayLike<number>) => Math.sqrt(Array.from(a).reduce((s, v) => s + v * v, 0))
const mean = (rows: number[][]) => rows[0].map((_, i) => rows.reduce((s, r) => s + r[i], 0) / rows.length)

/** A spectrum on descending channels read at ascending ones, linear between them. */
export function resample(grid: ArrayLike<number>, y: ArrayLike<number>, at: ArrayLike<number>) {
  let i = grid.length - 1
  return Float64Array.from(at, wn => {
    while (i > 1 && grid[i - 1] < wn) i--
    const t = Math.min(1, Math.max(0, (wn - grid[i]) / (grid[i - 1] - grid[i])))
    return y[i] + t * (y[i - 1] - y[i])
  })
}

/**
 * Each smoke against each factor: the cosine of the two shapes, and the non-negative mixture of all factors nearest to
 * the smoke, as percents of the mixture with every factor scaled to the same size. A label's values are means of its runs.
 */
export function scoreSmokes({ grid, smokes }: SmokeReferences, wn: Float64Array, profiles: Float64Array[]): SmokeScore[] {
  const factors = profiles.map(p => { const n = norm(p); return p.map(v => v / n) })
  const solve = coefficients(factors, new Float64Array(wn.length).fill(1))
  return smokes.map(({ label, runs }) => {
    const scored = runs.map(({ name, y }) => {
      const x = resample(grid, y, wn), size = norm(x), coef = Array.from(solve(x)), all = coef.reduce((a, b) => a + b, 0)
      return { name, cosine: factors.map(f => f.reduce((s, v, i) => s + v * x[i], 0) / size), mix: coef.map(c => 100 * c / all) }
    })
    return { label, runs: scored, cosine: mean(scored.map(r => r.cosine)), mix: mean(scored.map(r => r.mix)), y: mean(runs.map(r => r.y)) }
  })
}
