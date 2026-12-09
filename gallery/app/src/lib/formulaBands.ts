/**
 * Numbers that carry their uncertainty: every output of a formula graph (lib/formulaDag) evaluated across a range of
 * one or more of its parameters, e.g. the ceiling τ∞ across its 90 % interval, with the other parameters where the
 * reader left them. components/FormulaGraph shows the result under the graph (`bands`).
 *
 * The range is sampled on a grid with both ends, not read off the ends alone: a formula need not be monotonic in the
 * parameter. A sample with no value (null: past the ceiling, a formula that throws) is counted in `missing`, so the
 * readout can say the range is open rather than quietly narrower.
 */
import type { FormulaDag } from './formulaDag.ts'

export type BandRanges = Record<string, readonly [number, number]>

export interface OutputBand {
  /** the output at the given values (null when it has none) */
  value: number | null
  /** the smallest and largest value over the samples that have one; null when none has */
  lo: number | null
  hi: number | null
  /** how many of the samples have no value, of `samples` */
  missing: number
  samples: number
}

/** n evenly spaced values from a to b, both ends included */
export function grid(a: number, b: number, n: number): number[] {
  if (n <= 1 || a === b) return [a]
  return Array.from({ length: n }, (_, i) => (i === n - 1 ? b : a + ((b - a) * i) / (n - 1)))
}

/**
 * Each output that depends on one of the ranged parameters, at `values` and across `ranges` (the grid's product when
 * more than one parameter is ranged; `perAxis` samples on each, fewer when several are ranged so the product stays
 * near `maxSamples`). Outputs that read none of the ranged parameters are left out: their range is their value.
 */
export function formulaBands(dag: FormulaDag, values: Record<string, number>, ranges: BandRanges,
  { perAxis = 33, maxSamples = 1200 }: { perAxis?: number; maxSamples?: number } = {}): Record<string, OutputBand> {
  const params = Object.keys(ranges).filter((p) => p in dag.state.parameters && ranges[p].every(Number.isFinite))
  const affected = dag.state.formulas.filter((f) => f.has_fn && f.inputs.some((i) => params.includes(i))).map((f) => f.name)
  if (!params.length || !affected.length) return {}
  const n = Math.max(2, Math.min(perAxis, Math.floor(maxSamples ** (1 / params.length))))
  const axes = params.map((p) => { const [a, b] = ranges[p]; return grid(Math.min(a, b), Math.max(a, b), n) })
  const now = dag.compute(values).outputs
  const out: Record<string, OutputBand> = Object.fromEntries(affected.map((name) => [name, { value: now[name] ?? null, lo: null, hi: null, missing: 0, samples: 0 }]))
  // every point of the grid's product, as an odometer over the axes
  const idx = params.map(() => 0)
  for (;;) {
    const at = { ...values }
    params.forEach((p, i) => { at[p] = axes[i][idx[i]] })
    const { outputs } = dag.compute(at)
    for (const name of affected) {
      const b = out[name], v = outputs[name]
      b.samples++
      if (v == null || !Number.isFinite(v)) { b.missing++; continue }
      b.lo = b.lo == null ? v : Math.min(b.lo, v)
      b.hi = b.hi == null ? v : Math.max(b.hi, v)
    }
    let k = 0
    while (k < idx.length && ++idx[k] === axes[k].length) idx[k++] = 0
    if (k === idx.length) break
  }
  return out
}
