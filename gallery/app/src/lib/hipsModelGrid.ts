/**
 * How far apart Warren White's screen model and our saturating curve correct a site's filters, over a grid of his
 * amplitude α (rows) and our ceiling τ∞ (columns): the arithmetic behind the α × τ∞ picker on the Meeting page
 * "Warren White's model and ours" (pages/HipsWarrenGrid.tsx). Pure functions of the filters' optical depths, so
 * hipsModelGrid.test.mjs runs them in Node.
 *
 * Two measures, one per question:
 *   fabs  the typical gap between the two corrected values on the site's own filters: the root mean square, over the
 *         filters, of ln(k_ours / k_White), with k_ours = 1 / (1 − τ/τ∞) (hipsLinearise.correction) and k_White the
 *         screen's factor x/τ (hipsPattern.twoZoneFactor). Reported as a percentage (100 × the RMS of the log).
 *         A filter at or past τ∞ has no answer on our curve; a cell where more than MAX_PAST of them have none is
 *         left empty, as the screen grid on the page does.
 *   bend  the early bend: thickness variance of White's deposit minus ours, h(1 − h)(α − 1)²/ω² − 2/τ∞
 *         (hipsPattern.patternVariance, curveVariance). Zero where both start to bend alike; independent of the site.
 */
import { correction } from './hipsLinearise.ts'
import { IMPROVE_HOLES, curveVariance, patternVariance, twoZoneFactor } from './hipsPattern.ts'
import { median } from './stats.ts'

/** White's amplitude, top row first: up is more pattern, as on the page's screen grid. 10 is his published value */
export const GRID_ALPHAS: readonly number[] = [60, 50, 40, 35, 30, 25, 20, 17, 14, 12, 10, 8, 7, 6, 5, 4, 3.5, 3, 2.5, 2, 1.75, 1.5, 1.25, 1]
/** our ceiling, 1 to 6 in steps of 0.2 */
export const GRID_CEILINGS: readonly number[] = Array.from({ length: 26 }, (_, j) => Math.round((1 + 0.2 * j) * 10) / 10)
/** the most filters a cell may leave without an answer on our curve before it is drawn empty */
export const MAX_PAST = 0.05

export const GAP_METRICS = ['fabs', 'bend'] as const
export type GapMetric = (typeof GAP_METRICS)[number]

export interface FabsGap {
  /** RMS of ln(k_ours / k_White) over the filters both can read; NaN with none */
  rms: number
  /** median of k_ours / k_White: above 1, our curve corrects more */
  ratio: number
  /** filters both read, and filters at or past τ∞ */
  n: number
  past: number
}

/** White's factor on each filter for one α: worked out once per row, as it does not depend on τ∞ */
export function screenFactors(taus: ArrayLike<number>, alpha: number, h: number = IMPROVE_HOLES): Float64Array {
  const out = new Float64Array(taus.length)
  for (let i = 0; i < taus.length; i++) out[i] = twoZoneFactor(taus[i], alpha, h)
  return out
}

/** the gap between our curve at `ceiling` and White's factors (from screenFactors) on the same filters */
export function fabsGap(taus: ArrayLike<number>, white: ArrayLike<number>, ceiling: number): FabsGap {
  let sum = 0, n = 0, past = 0
  const logs: number[] = []
  for (let i = 0; i < taus.length; i++) {
    const ours = correction(taus[i], ceiling), w = white[i]
    if (!Number.isFinite(ours)) { past++; continue }
    if (!(w > 0)) continue
    const d = Math.log(ours / w)
    sum += d * d; n++; logs.push(d)
  }
  return { rms: n ? Math.sqrt(sum / n) : NaN, ratio: n ? Math.exp(median(logs)) : NaN, n, past }
}

/** whether a cell has an answer for enough of the filters to be drawn */
export const usable = (g: Pick<FabsGap, 'n' | 'past'>): boolean => g.n > 0 && g.past <= MAX_PAST * (g.n + g.past)

/** the early-bend gap: White's thickness variance minus ours */
export const bendGap = (alpha: number, ceiling: number, h: number = IMPROVE_HOLES): number => patternVariance(alpha, h) - curveVariance(ceiling)

/** every cell of the grid, and White's factors per row (for the ridge) */
export function gapTable(taus: ArrayLike<number>, alphas: readonly number[] = GRID_ALPHAS, ceilings: readonly number[] = GRID_CEILINGS, h: number = IMPROVE_HOLES) {
  const white = alphas.map((a) => screenFactors(taus, a, h))
  const cells = white.map((w) => ceilings.map((c) => fabsGap(taus, w, c)))
  return { white, cells }
}

export interface Best { value: number; gap: number; /** the best is at an end of the searched range, so it may lie beyond */ edge: boolean }

/** golden-section minimum of f on [lo, hi] */
function golden(f: (v: number) => number, lo: number, hi: number, iters = 40): number {
  const g = (Math.sqrt(5) - 1) / 2
  let a = lo, b = hi, c = b - g * (b - a), d = a + g * (b - a), fc = f(c), fd = f(d)
  for (let k = 0; k < iters && b - a > 1e-6; k++) {
    if (fc < fd) { b = d; d = c; fd = fc; c = b - g * (b - a); fc = f(c) }
    else { a = c; c = d; fc = fd; d = a + g * (b - a); fd = f(d) }
  }
  return (a + b) / 2
}

/** minimise a gap over [lo, hi]: a coarse scan (so a cell with no answer is skipped), then golden section around the best */
function minimise(gapAt: (v: number) => number, lo: number, hi: number, steps: number, log: boolean): Best | null {
  const to = (u: number) => (log ? Math.exp(u) : u), from = (v: number) => (log ? Math.log(v) : v)
  const a = from(lo), b = from(hi), du = (b - a) / steps
  let bestK = -1, bestGap = Infinity
  for (let k = 0; k <= steps; k++) {
    const g = gapAt(to(a + k * du))
    if (g < bestGap) { bestGap = g; bestK = k }
  }
  if (bestK < 0) return null
  const left = Math.max(a, a + (bestK - 1) * du), right = Math.min(b, a + (bestK + 1) * du)
  const u = golden((x) => { const g = gapAt(to(x)); return Number.isFinite(g) ? g : Infinity }, left, right)
  const gu = gapAt(to(u))
  const [value, gap] = Number.isFinite(gu) && gu <= bestGap ? [to(u), gu] : [to(a + bestK * du), bestGap]
  const edgeTol = du * 0.51
  return { value, gap, edge: from(value) - a < edgeTol || b - from(value) < edgeTol }
}

/** the fabs gap of one (α, τ∞), NaN where the cell would be empty */
const fabsAt = (taus: ArrayLike<number>, white: ArrayLike<number>, ceiling: number) => { const g = fabsGap(taus, white, ceiling); return usable(g) ? g.rms : NaN }

/** our ceiling that corrects the filters most like White's screen at one α (its factors from screenFactors) */
export function bestCeiling(taus: ArrayLike<number>, white: ArrayLike<number>, range: readonly [number, number] = [GRID_CEILINGS[0], GRID_CEILINGS[GRID_CEILINGS.length - 1]]): Best | null {
  return minimise((c) => { const g = fabsAt(taus, white, c); return Number.isFinite(g) ? g : Infinity }, range[0], range[1], 50, false)
}

/** White's α that corrects the filters most like our curve at one ceiling */
export function bestAlpha(taus: ArrayLike<number>, ceiling: number, h: number = IMPROVE_HOLES, range: readonly [number, number] = [1, GRID_ALPHAS[0]]): Best | null {
  return minimise((a) => { const g = fabsAt(taus, screenFactors(taus, a, h), ceiling); return Number.isFinite(g) ? g : Infinity }, range[0], range[1], 40, true)
}

/** the ceiling whose early bend matches White's screen at α: 2 / variance (Infinity with no pattern) */
export const bendCeiling = (alpha: number, h: number = IMPROVE_HOLES): number => 2 / patternVariance(alpha, h)

/**
 * The α whose early bend matches our curve at a ceiling, or null where no α can: the screen's variance rises with α
 * to at most (1 − h)/h, so a ceiling under 2h/(1 − h) (3.52 on IMPROVE's screen) bends earlier than any pattern on it.
 */
export function bendAlpha(ceiling: number, h: number = IMPROVE_HOLES): number | null {
  const want = curveVariance(ceiling)
  if (!(want < (1 - h) / h)) return null
  let lo = 0, hi = Math.log(1e9)
  for (let k = 0; k < 100; k++) {
    const mid = (lo + hi) / 2
    if (patternVariance(Math.exp(mid), h) < want) lo = mid; else hi = mid
  }
  return Math.exp((lo + hi) / 2)
}

/**
 * Where a value sits along a grid axis, in cells from the first cell's centre (0) to the last's (n − 1), interpolated
 * linearly (or in log for α) between neighbours; the axis may run either way. Clamped to the ends, with `inside` false
 * for a value beyond them; null for a value that is not a number.
 */
export function axisPosition(values: readonly number[], v: number, log = false): { pos: number; inside: boolean } | null {
  if (!Number.isFinite(v) || !values.length) return null
  const t = (x: number) => (log ? Math.log(x) : x)
  const tv = t(v)
  const n = values.length
  if (n === 1) return { pos: 0, inside: v === values[0] }
  const up = t(values[n - 1]) > t(values[0])
  const lo = up ? t(values[0]) : t(values[n - 1]), hi = up ? t(values[n - 1]) : t(values[0])
  if (tv < lo - 1e-12 || tv > hi + 1e-12) return { pos: (tv < lo) === up ? 0 : n - 1, inside: false }
  for (let i = 0; i < n - 1; i++) {
    const a = t(values[i]), b = t(values[i + 1])
    if ((tv - a) * (tv - b) <= 0) return { pos: a === b ? i : i + (tv - a) / (b - a), inside: true }
  }
  return { pos: n - 1, inside: true }
}

/** the grid cell nearest a point (α, τ∞), for keyboard focus and the selected cell's outline */
export function nearestCell(alpha: number, ceiling: number, alphas: readonly number[] = GRID_ALPHAS, ceilings: readonly number[] = GRID_CEILINGS): [number, number] | null {
  const r = axisPosition(alphas, alpha, true), c = axisPosition(ceilings, ceiling)
  return r && c ? [Math.round(r.pos), Math.round(c.pos)] : null
}
