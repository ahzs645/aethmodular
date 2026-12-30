/**
 * Every public Addis filter as one record: its spectrum, factor amounts, measured species, the lignin peak and the
 * 24 hours of soot it sampled. All of it is worked out in the browser from files the gallery publishes, for the
 * charts of charts/pmf/EveryFilter.tsx and FilterMap.tsx.
 */
import type { FilterRow } from './types'
import type { SiteScan } from './publicScans.ts'
import { baseFilterId } from './filterId.ts'
import { patterns, type FixedRun } from './fixedPmf.ts'
import { ranks } from './stats.ts'

export interface AddisFilter {
  id: string; date: string; month: number
  /** the baselined spectrum in `Spectra.wn` bins, scaled so its mean height is 1 */
  shape: Float64Array
  /** the spectrum's mean height, absorbance: `shape` times this is the spectrum itself */
  height: number
  /** µg/m³ of organic matter by factor, in the order of `patterns`, and the same as shares */
  mass: number[]; share: number[]
  row: FilterRow | null
  /** height of the narrow lignin peak per m³ of air, 10⁻⁴ absorbance */
  lignin: number | null
  /** black carbon in the hours from 09:00 to 08:00 the next day, µg/m³; null when under 20 were measured */
  soot: (number | null)[] | null
}
/** `cut` is the first bin past the gap the model leaves out (2500 to 2300 cm⁻¹) */
export interface Spectra { wn: number[]; cut: number; factors: Float64Array[]; filters: AddisFilter[] }
export const FIRST_HOUR = 9
export const clockHour = (i: number) => (FIRST_HOUR + i) % 24

/** Channels in runs of `size`, never across a gap in the grid. */
export function binning(grid: ArrayLike<number>, size: number) {
  const bins: number[][] = []
  let run: number[] = []
  for (let i = 0; i < grid.length; i++) {
    if (run.length === size || (run.length && Math.abs(grid[i] - grid[i - 1]) > 20)) { bins.push(run); run = [] }
    run.push(i)
  }
  if (run.length) bins.push(run)
  return bins
}
const binned = (x: ArrayLike<number>, bins: number[][]) => bins.map(b => b.reduce((s, i) => s + x[i], 0) / b.length)
/** Mean height 1: a mixture of such shapes is then a weighted average of them, so it lies between them on the map. */
export function level(x: ArrayLike<number>, bins: number[][]) {
  const y = binned(x, bins), mean = y.reduce((a, b) => a + b, 0) / y.length
  return Float64Array.from(y, v => v / mean)
}

const ligninGrid = Array.from({ length: 39 }, (_, i) => 1476 + 2 * i)
/** Weights that read the narrow peak's height off a scan: the least-squares fit of gallery/data/export_wood_smoke.py. */
const ligninWeights = (() => {
  const bump = (c: number, s: number) => (w: number) => Math.exp(-.5 * ((w - c) / s) ** 2), t = (w: number) => (w - 1514) / 38
  const terms = [(w: number) => t(w) ** 2, t, () => 1, bump(1526, 15), bump(1515, 7)]
  const columns = terms.map(f => ligninGrid.map(f)), dot = (a: number[], b: number[]) => a.reduce((s, v, i) => s + v * b[i], 0)
  // the last column less its projection on the others, by two passes of Gram-Schmidt
  const basis: number[][] = []
  const clear = (v: number[]) => { for (let pass = 0; pass < 2; pass++) for (const b of basis) { const d = dot(v, b); v = v.map((x, i) => x - d * b[i]) } return v }
  for (const c of columns.slice(0, 4)) { const v = clear(c), n = Math.sqrt(dot(v, v)); basis.push(v.map(x => x / n)) }
  const own = clear(columns[4]), size = dot(own, own)
  return own.map(v => v / size)
})()
/** A scan on its own even, falling grid, read for the lignin peak. */
function ligninOf(s: SiteScan) {
  const step = (s.last - s.first) / (s.total - 1)
  return ligninGrid.reduce((sum, w, i) => {
    const at = (w - s.first) / step, k = Math.min(s.y!.length - 2, Math.floor(at))
    return sum + ligninWeights[i] * (s.y![k] + (at - k) * (s.y![k + 1] - s.y![k]))
  }, 0)
}
/** Lignin peak per m³ by filter, less the mean of the site's field blanks. */
export function ligninPeaks(scans: SiteScan[]) {
  const usable = scans.filter(s => s.y), blanks = usable.filter(s => s.type === 'FB' && s.status === 'blank').map(ligninOf)
  const zero = blanks.reduce((a, b) => a + b, 0) / blanks.length
  return new Map(usable.filter(s => s.status === 'eligible').map(s => [baseFilterId(s.id), 1e4 * (ligninOf(s) - zero) / s.volume!]))
}

export interface Hourly { first: string; IR: (number | null)[] }
const time = (s: string) => Date.parse(s.replace(' ', 'T') + ':00Z')
/** The hourly soot one filter sampled, by clock hour from 09:00. */
export function sootOf(start: string | undefined, hourly: Hourly, least = 20) {
  if (!start) return null
  const at = Math.floor((Math.floor(time(start) / 36e5) * 36e5 - time(hourly.first)) / 36e5), from = Number(start.slice(11, 13))
  const out = Array<number | null>(24).fill(null)
  for (let i = 0; i < 24; i++) { const v = hourly.IR[at + i]; if (v != null) out[(from + i - FIRST_HOUR + 24) % 24] = v / 1000 }
  return out.filter(v => v !== null).length >= least ? out : null
}

export function buildSpectra(run: Pick<FixedRun, 'grid' | 'profiles' | 'byId'>, rows: FilterRow[], scans: SiteScan[], hourly: Hourly, starts: Record<string, string>): Spectra {
  const bins = binning(run.grid, 5), wn = bins.map(b => b.reduce((s, i) => s + run.grid[i], 0) / b.length)
  const byId = new Map(rows.map(r => [r.id, r])), lignin = ligninPeaks(scans)
  const filters = [...run.byId.values()].filter(s => s.id.startsWith('ETAD-')).map((s): AddisFilter => {
    const id = baseFilterId(s.id), { mass, total } = s.fits[0]
    return { id, date: s.date, month: Number(s.date.slice(5, 7)), shape: level(s.x, bins), height: binned(s.x, bins).reduce((a, b) => a + b, 0) / bins.length, mass, share: mass.map(m => total > 0 ? m / total : 0),
      row: byId.get(id) ?? null, lignin: lignin.get(id) ?? null, soot: sootOf(starts[id], hourly) }
  }).sort((a, b) => a.date.localeCompare(b.date) || a.id.localeCompare(b.id))
  return { wn, cut: wn.findIndex((w, i) => i > 0 && w - wn[i - 1] > 100), factors: run.profiles.map(p => level(p, bins)), filters }
}

export const meanOf = (list: ArrayLike<number>[]) => Float64Array.from({ length: list[0]?.length ?? 0 }, (_, i) => list.reduce((s, x) => s + x[i], 0) / list.length)

/** The flat map that keeps most of the differences between the shapes: their first two principal directions. */
export function flatMap(shapes: Float64Array[]) {
  const centre = meanOf(shapes), d = shapes.map(x => x.map((v, i) => v - centre[i])), n = d.length
  const gram = d.map(a => d.map(b => a.reduce((s, v, i) => s + v * b[i], 0)))
  const total = gram.reduce((s, row, i) => s + row[i], 0), axes: Float64Array[] = [], kept: number[] = [], found: number[][] = []
  for (let k = 0; k < 2; k++) {
    let v = Array.from({ length: n }, (_, i) => Math.cos(1 + i * (k + 1)))
    for (let step = 0; step < 300; step++) {
      for (const f of found) { const p = f.reduce((s, x, i) => s + x * v[i], 0); v = v.map((x, i) => x - p * f[i]) }
      const next = gram.map(row => row.reduce((s, x, i) => s + x * v[i], 0)), size = Math.hypot(...next)
      v = next.map(x => x / size)
    }
    const value = gram.reduce((s, row, i) => s + v[i] * row.reduce((t, x, j) => t + x * v[j], 0), 0)
    found.push(v); kept.push(value / total)
    const axis = new Float64Array(centre.length)
    d.forEach((x, i) => x.forEach((y, j) => { axis[j] += v[i] * y / Math.sqrt(value) }))
    axes.push(axis)
  }
  const raw = (x: ArrayLike<number>) => axes.map(a => a.reduce((s, v, i) => s + v * (x[i] - centre[i]), 0))
  const place = (x: ArrayLike<number>) => { const [px, py] = raw(x); return { x: px * sign[0], y: py * sign[1] } }
  const sign = [1, 1]
  return { kept, place,
    /** a direction has no sign of its own: turn the map so that shape `a` is to the right and `b` is up */
    turn(a: ArrayLike<number>, b: ArrayLike<number>) { sign[0] = Math.sign(raw(a)[0]) || 1; sign[1] = Math.sign(raw(b)[1]) || 1 },
    /** how much of a shape's difference from the average filter the flat map leaves out, 0 to 1 */
    away(x: ArrayLike<number>) {
      const [px, py] = raw(x), all = centre.reduce((s, c, i) => s + (x[i] - c) ** 2, 0)
      return Math.sqrt(Math.max(0, 1 - (px * px + py * py) / all))
    } }
}

/** What the filters can be put in order of. */
export const orders = ['Date', 'Similarity', ...patterns, 'Lignin peak', 'Potassium', 'Black carbon'] as const
export type Order = typeof orders[number]
const number = (v: unknown) => typeof v === 'number' && Number.isFinite(v) ? v : null
export function valueOf(f: AddisFilter, order: Order, alike: (f: AddisFilter) => number): number | null {
  if (order === 'Date') return Date.parse(f.date)
  if (order === 'Similarity') return alike(f)
  if (order === 'Lignin peak') return f.lignin
  if (order === 'Potassium') return number(f.row?.Potassium)
  if (order === 'Black carbon') return number(f.row?.['HIPS BC'])
  return 100 * f.share[patterns.indexOf(order)]
}
export function ordered(list: AddisFilter[], order: Order, alike: (f: AddisFilter) => number) {
  return list.map(f => ({ f, v: valueOf(f, order, alike) })).filter((d): d is { f: AddisFilter; v: number } => d.v !== null).sort((a, b) => a.v - b.v)
}
/** The two groups an order compares: its lowest and highest quarter, or for dates the dry and the wet end of the year. */
export function ends(list: { f: AddisFilter }[], order: Order): { label: string; filters: AddisFilter[] }[] {
  const all = list.map(d => d.f)
  if (order === 'Date') return [{ label: 'Nov–Jan', filters: all.filter(f => [11, 12, 1].includes(f.month)) }, { label: 'Jul–Sep', filters: all.filter(f => [7, 8, 9].includes(f.month)) }]
  const q = Math.floor(all.length / 4)
  return [{ label: 'Lowest quarter', filters: all.slice(0, q) }, { label: 'Highest quarter', filters: all.slice(all.length - q) }]
}
/** Mean soot by hour over days that have one, and over a span of clock hours. */
export const meanDay = (list: AddisFilter[]) => Array.from({ length: 24 }, (_, i) => {
  const v = list.flatMap(f => f.soot?.[i] ?? [])
  return v.length ? v.reduce((a, b) => a + b, 0) / v.length : 0
})
export const during = (day: number[], hours: number[]) => hours.reduce((s, h) => s + day[(h - FIRST_HOUR + 24) % 24], 0) / hours.length

/** Rank correlation; `within` also takes out each month's own level, so a shared season cannot make a link. */
export function tie(pairs: { a: number | null; b: number | null; month: string }[], within: boolean, least = 60) {
  const kept = pairs.filter((p): p is { a: number; b: number; month: string } => p.a !== null && p.b !== null)
  if (kept.length < least) return null
  const centred = (v: number[]) => {
    const r = ranks(v), sums = new Map<string, [number, number]>()
    kept.forEach((p, i) => { const s = sums.get(within ? p.month : '') ?? [0, 0]; sums.set(within ? p.month : '', [s[0] + r[i], s[1] + 1]) })
    return r.map((x, i) => { const s = sums.get(within ? kept[i].month : '')!; return x - s[0] / s[1] })
  }
  const a = centred(kept.map(p => p.a)), b = centred(kept.map(p => p.b)), dot = (x: number[], y: number[]) => x.reduce((s, v, i) => s + v * y[i], 0)
  const size = Math.sqrt(dot(a, a) * dot(b, b))
  return size > 0 ? { r: dot(a, b) / size, n: kept.length } : null
}

export const kinds = ['Carbon', 'Organic groups', 'Ions', 'Dust', 'Metals', 'Lignin peak'] as const
/** The measurements placed against two factors. `field` is the column of the filter record. */
export const measures: { field: string; label: string; kind: typeof kinds[number] }[] = [
  { field: 'EC (FTIR)', label: 'EC', kind: 'Carbon' }, { field: 'OC (FTIR)', label: 'OC', kind: 'Carbon' }, { field: 'HIPS BC', label: 'Black carbon', kind: 'Carbon' },
  { field: 'Alkane CH', label: 'C–H', kind: 'Organic groups' }, { field: 'Alcohol COH', label: 'Alcohol O–H', kind: 'Organic groups' },
  { field: 'Carboxylic COOH', label: 'COOH', kind: 'Organic groups' }, { field: 'Non-acid CO', label: 'Other C=O', kind: 'Organic groups' },
  ...['Sulfate', 'Nitrate', 'Ammonium', 'Potassium', 'Sodium'].map(f => ({ field: f, label: f, kind: 'Ions' as const })), { field: 'Chlorine', label: 'Chlorine', kind: 'Ions' },
  ...['Silicon', 'Aluminum', 'Iron', 'Titanium', 'Manganese'].map(f => ({ field: f, label: f, kind: 'Dust' as const })), { field: 'Calcium (element)', label: 'Calcium', kind: 'Dust' },
  ...['Zinc', 'Lead', 'Arsenic', 'Copper', 'Selenium', 'Vanadium'].map(f => ({ field: f, label: f, kind: 'Metals' as const })),
  { field: 'lignin', label: 'Lignin peak', kind: 'Lignin peak' },
]
export const measured = (f: AddisFilter, field: string) => field === 'lignin' ? f.lignin : number(f.row?.[field])
