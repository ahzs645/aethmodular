import type { SpectrumSeries } from '@/components/SpectrumPlot'
import { SPECTRAL_REGION } from './theme.ts'
export * from '@ahzs645/graph-kit/spectra'

/** a NaN between channels more than `step` cm⁻¹ apart, so a line breaks across the unmodelled window */
export function withGap(wn: readonly number[], ys: readonly (readonly number[])[], step = 10): { wn: number[]; ys: number[][] } {
  const w: number[] = [], out: number[][] = ys.map(() => [])
  wn.forEach((v, i) => {
    if (i > 0 && Math.abs(v - wn[i - 1]) > step) { w.push((v + wn[i - 1]) / 2); out.forEach((o) => o.push(NaN)) }
    w.push(v); ys.forEach((y, k) => out[k].push(y[i]))
  })
  return { wn: w, ys: out }
}

export function spectrumLines(wn: number[], rows: { label: string; color: string; y: number[]; dash?: string }[]): SpectrumSeries[] {
  const g = withGap(wn, rows.map(r => r.y))
  return rows.map((r, i) => ({ ...r, id: r.label, group: r.label, role: 'line', width: 1.6, wn: g.wn, y: g.ys[i] }))
}

export const QUIET: [number, number] = [2500, 2000]

// Display ranges follow run_meeting_20261028.stage_vip, plus the shared
// calibration grid and VIBES quiet window. These never mask the model inputs.
const ranges = [
  { key: 'common', label: 'Shared grid', high: 4000, low: 1425 },
  { key: 'high', label: 'High wavenumbers', high: 4000, low: 3600 },
  { key: 'oh', label: 'O–H / N–H', high: 3600, low: 3000 },
  { key: 'ch', label: 'C–H', high: 3000, low: 2800 },
  { key: 'mid', label: 'Midrange', high: 2800, low: 2000 },
  { key: 'quiet', label: 'Quiet window', high: QUIET[0], low: QUIET[1] },
  { key: 'carbonyl', label: 'Carbonyl', high: 1800, low: 1650 },
  { key: 'lower', label: 'Lower band', high: 1650, low: 1425 },
  { key: 'below', label: 'Below 1425', high: 1425, low: 500 },
  { key: 'ptfe', label: 'PTFE C–F', high: SPECTRAL_REGION.ptfe.hi, low: SPECTRAL_REGION.ptfe.lo },
]
export const SPECTRUM_RANGE_KEYS = ['full', ...ranges.map(r => r.key)]

export interface SpectralInterval { hi: number; lo: number; label?: string; short?: string; custom?: boolean }
export type BandDisplay = 'gaps' | 'shaded'
type SpectrumRange = { key: string; label: string; high: number; low: number; group?: string }

/** Nominal limits from the selected similarity mask. Display-bin membership
 * still comes from the export, where a bin can straddle a boundary. */
export function selectionBands(mask?: { key?: string; co2_low: number | null; co2_high?: number | null; upper: number | null }) {
  if (!mask) return []
  const { co2, aboveCH, ptfe, belowOct1 } = SPECTRAL_REGION
  const fill = ptfe.fill
  return [
    ...(mask.upper == null ? [] : [{ hi: aboveCH.hi, lo: mask.upper, short: '>' + mask.upper, fill }]),
    ...(mask.co2_low == null ? [] : [{ hi: mask.co2_high ?? co2.hi, lo: mask.co2_low, short: co2.short, fill }]),
    ...(mask.key === 'oct1' ? [ptfe, belowOct1] : []),
  ]
}

// Matching a standard range retains its existing URL. Reference bands with
// different limits (e.g. the narrower Addis PTFE annotation) keep their own.
export function bandKey({ hi, lo, custom }: SpectralInterval) {
  if (custom) return `custom-${hi}-${lo}`
  return ranges.find(r => r.high === hi && r.low === lo)?.key ?? `band-${hi}-${lo}`
}

export function spectrumRanges(high: number, low: number, marks: readonly SpectralInterval[] = [], group = 'Marked bands'): SpectrumRange[] {
  const marked = marks.filter(m => m.hi > low && m.lo < high)
    .map(m => ({ key: bandKey(m), label: m.short ?? m.label ?? 'Band', high: Math.min(high, m.hi), low: Math.max(low, m.lo), group: m.custom ? 'Custom regions' : group }))
    .filter(r => r.high < high || r.low > low || r.group === 'Custom regions')
    .sort((a, b) => a.group === b.group ? b.high - a.high : a.group === 'Custom regions' ? -1 : 1)
  // Native channels end just inside the nominal limits (e.g. 3998.4, 1425.8).
  // Do not offer an unsupported band or extend the plot beyond the source.
  const other = ranges
    .filter(r => r.high <= high + 2 && r.low >= low - 2)
    .filter(r => !marked.some(m => m.key === r.key || (m.group !== 'Custom regions' && m.label === r.label)))
    .map(r => ({ ...r, high: Math.min(high, r.high), low: Math.max(low, r.low) }))
    .filter(r => r.high < high - 2 || r.low > low + 2)
  return [{ key: 'full', label: 'Full range', high, low }, ...marked,
    ...other.map(r => marked.length ? { ...r, group: 'Other ranges' } : r)]
}

/** Each channel's fraction of the entire fitted model's VIP². Always normalize
 * before windowing, so zooming cannot change a channel's share. */
export function vipSquaredFractions(vip: readonly number[]) {
  const total = vip.reduce((sum, v) => sum + v * v, 0)
  return vip.map(v => total > 0 ? v * v / total : NaN)
}

/** The Oct 28 meeting assigns a boundary channel to the lower-wavenumber
 * band (low < wn ≤ high). No coverage is different from a measured zero. */
export function visibleShare(wn: ArrayLike<number>, shares: ArrayLike<number>, high: number, low: number) {
  let total = 0, count = 0
  for (let i = 0; i < wn.length; i++) {
    if (wn[i] <= high && wn[i] > low && Number.isFinite(shares[i])) {
      total += shares[i]
      count++
    }
  }
  return count ? total : null
}
