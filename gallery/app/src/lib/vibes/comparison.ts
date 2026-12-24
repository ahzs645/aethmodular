import { mean, percentChange } from '../stats.ts'
import { fmt, signed } from '../format.ts'
import { QUIET } from '../spectra.ts'
import type { VibesBackgroundMeta } from './client.ts'
import type { VibesFit } from './solver.ts'
import type { UniformGrid } from './resample.ts'

interface ScanEntry {
  key: string; filter: string; analysis: number; site: string; type: string; date: string; qc: number
  flagged: boolean; lotSpecific?: boolean; iterations: number; sigma: number | null; elbo: number | null
  referenceEC: number | null; refitEC: number | null
  block: number; offset: number
}
export interface ComparisonData {
  schema_version: number; background_sha256: string; grid: UniformGrid; rank: number; tau: number
  calibration: { mean: number[]; coefficient: number[]; intercept: number; components: number }
  sites: Record<string, string>; blocks: string[]; scans: ScanEntry[]
}
export interface LibraryScan extends ScanEntry { id: string; label: string; city: string; group: string; ecChange: number | null }
export interface ReferenceScan extends LibraryScan { raw: Float32Array; baseline: Float32Array | null }

export { QUIET }
export const DEFAULT_SCANS = ['ETAD-0053', 'ETAD-0001']
export const SCAN_ORDERS = ['change', 'presets'] as const
type LibraryView = 'fixed' | typeof SCAN_ORDERS[number]

/** A repeated filter still counts as one physical filter, but each scan needs a stable link and chip. */
export function checkComparison(data: ComparisonData, meta: VibesBackgroundMeta): LibraryScan[] {
  if (data.schema_version !== 2) throw new Error('Unsupported comparison data version')
  const { grid, calibration, scans, blocks, sites } = data
  if (data.background_sha256 !== meta.sha256 || data.rank !== meta.rank || data.tau !== meta.tau
      || grid.n !== meta.grid.n || grid.first !== meta.grid.first || grid.last !== meta.grid.last) {
    throw new Error('The reference scans and browser background do not match')
  }
  const vector = (v: number[]) => v.length === grid.n && v.every(Number.isFinite)
  if (calibration.components !== 4 || !vector(calibration.mean) || !vector(calibration.coefficient) || !Number.isFinite(calibration.intercept)
      || !scans.every(s => sites[s.site] && blocks[s.block] && Number.isInteger(s.offset) && s.offset >= 0 && s.offset % 4 === 0
        && Number.isInteger(s.analysis) && Number.isInteger(s.iterations) && typeof s.flagged === 'boolean'
        && (s.sigma === null ? s.elbo === null && s.referenceEC === null && !s.flagged
          : s.sigma > 0 && Number.isFinite(s.sigma) && Number.isFinite(s.elbo) && Number.isFinite(s.referenceEC))
        && (s.refitEC === null || Number.isFinite(s.refitEC)))
      || new Set(scans.map(s => s.analysis)).size !== scans.length
      || !DEFAULT_SCANS.every(id => scans.some(s => s.key === id))) {
    throw new Error('Incomplete reference scans or EC calibration')
  }
  const counts = new Map<string, number>()
  for (const s of scans) counts.set(s.key, (counts.get(s.key) ?? 0) + 1)
  return scans.map(s => {
    const repeat = counts.get(s.key)! > 1
    const city = sites[s.site]
    const group = DEFAULT_SCANS.includes(s.key) ? 'Starting pair'
      : s.site === 'ETAD' && s.type === 'PM2.5' && s.flagged ? 'Of interest · Addis early stops'
      : 'Library · ' + s.site + ' · ' + city
    const ecChange = s.type === 'PM2.5' ? percentChange(s.referenceEC, s.refitEC) : null
    return { ...s, city, group, ecChange, id: repeat ? s.key + '@' + s.analysis : s.key,
      label: repeat ? s.key + ' · #' + s.analysis : s.key }
  }).sort((a, b) => {
    const order = (s: LibraryScan) => s.group === 'Starting pair' ? DEFAULT_SCANS.indexOf(s.key) : s.group.startsWith('Of interest') ? 2 : 3
    return order(a) - order(b) || a.key.localeCompare(b.key) || a.analysis - b.analysis
  })
}

export const sampleType = (s: LibraryScan) => s.type === 'FB' ? 'Field blank' : s.type
export const sampleStatus = (s: LibraryScan) => s.sigma === null ? 'Newton only' : s.flagged ? 'Early stop'
  : s.key === 'ETAD-0001' ? 'Comparison' : 'Original fit'

/** Signed change from original pyvibes to the Newton refit. */
export function formatECChange(change: number | null) {
  if (change === null) return '—'
  if (change === 0) return '0 %'
  if (Math.abs(change) < 0.00005) return '≈0 %'
  return signed(change, Math.abs(change) < 0.01 ? 4 : 2) + ' %'
}

/** Sort unrounded magnitudes, preserving panel order and keeping unranked scans searchable. */
export function sampleOptions(library: readonly LibraryScan[], view: LibraryView) {
  const magnitude = (s: LibraryScan) => s.ecChange === null ? -1 : Math.abs(s.ecChange)
  const sorted = view !== 'change' ? library : [...library].sort((a, b) =>
    magnitude(b) - magnitude(a) || a.key.localeCompare(b.key) || a.analysis - b.analysis)
  return sorted.map(s => sampleOption(s, view))
}

export function sampleOption(s: LibraryScan, view: LibraryView = 'fixed') {
  const repeat = s.id !== s.key ? ' · Repeat' : ''
  const status = sampleStatus(s)
  const label = s.key + (status === 'Original fit' ? '' : ' · ' + status) + repeat
  const detail = [s.city, sampleType(s), s.date, 'QC ' + s.qc]
  const title = [s.filter, 'analysis ' + s.analysis, s.type, status, s.group]
  const option = { key: s.id, filterKey: s.key, label }
  if (s.lotSpecific) detail.push('Lot 241/241a')
  // The title is searchable and shown on hover. Keep Newton results out of the entire fixed-σ picker.
  if (view === 'fixed') return {
    ...option, group: s.group, detail: detail.filter(Boolean).join(' · '),
    hint: '#' + s.analysis, title: title.join(' · '),
  }
  const group = view === 'presets' ? s.group : s.ecChange === null ? 'No EC percentage' : 'Largest EC changes first'
  const nonpositive = s.type === 'PM2.5' && s.referenceEC !== null && s.referenceEC <= 0
  const direction = s.ecChange === null || s.ecChange === 0 ? '' : s.ecChange > 0 ? 'increase' : 'decrease'
  const comparison = s.type === 'PM2.5' && s.referenceEC !== null && s.refitEC !== null
    ? 'EC ' + fmt(s.referenceEC, 4) + ' → ' + fmt(s.refitEC, 4) + ' µg/filter' : ''
  return {
    ...option, group, detail: [...detail, '#' + s.analysis, nonpositive && 'Original EC ≤ 0'].filter(Boolean).join(' · '),
    hint: formatECChange(s.ecChange),
    title: [...title, comparison, direction].filter(Boolean).join(' · '),
  }
}

/** Original float32 values on the exact model grid. The native gallery display traces are rounded. */
export function decodeScan(s: LibraryScan, buffer: ArrayBuffer, n: number): ReferenceScan {
  const at = s.offset + 4
  if (at + 4 * n * (s.sigma === null ? 1 : 2) > buffer.byteLength || new DataView(buffer).getUint32(s.offset, true) !== s.analysis) {
    throw new Error(s.label + ' does not match its archived spectrum')
  }
  const raw = new Float32Array(buffer, at, n)
  const baseline = s.sigma === null ? null : new Float32Array(buffer, at + n * 4, n)
  if (!raw.every(Number.isFinite) || (baseline && !baseline.every(Number.isFinite))) throw new Error(s.label + ' has incomplete spectra')
  return { ...s, raw, baseline }
}

/** Apply the same frozen PLS coefficients to both corrections. Only the plotted series is in mAU. */
function correction(scan: ReferenceScan, baseline: ArrayLike<number>, wn: number[], model: ComparisonData['calibration']) {
  let ec = model.intercept
  const quiet: number[] = []
  const signal = Float64Array.from(scan.raw, (value, j) => {
    const v = value - baseline[j]
    ec += (v - model.mean[j]) * model.coefficient[j]
    if (wn[j] <= QUIET[0] && wn[j] >= QUIET[1]) quiet.push(Math.abs(v) * 1000)
    return v * 1000
  })
  return { signal, ec, quiet: mean(quiet) }
}

export function compareScan(scan: ReferenceScan, wn: number[], model: ComparisonData['calibration'], fit: VibesFit, refit: boolean) {
  if (!fit.certified || fit.fitted !== refit || !Number.isFinite(fit.gap) || !Number.isFinite(fit.sigma) || !(fit.sigma > 0)
      || (refit ? fit.status !== 'converged' || !Number.isFinite(fit.elbo) : fit.sigma !== scan.sigma)
      || fit.baseline.length !== wn.length || !fit.baseline.every(Number.isFinite)) {
    throw new Error(scan.label + ' did not pass the solver checks')
  }
  const saved = scan.baseline && correction(scan, scan.baseline, wn, model)
  const live = correction(scan, fit.baseline, wn, model)
  let maxDiff: number | null = null
  if (scan.baseline) {
    maxDiff = 0
    for (let i = 0; i < wn.length; i++) maxDiff = Math.max(maxDiff, Math.abs(scan.baseline[i] - fit.baseline[i]))
  }
  // Compare against archived predictions only when the model and solver match.
  if (!Number.isFinite(live.ec) || (saved && (!Number.isFinite(saved.ec) || scan.referenceEC === null || Math.abs(saved.ec - scan.referenceEC) >= 1e-7))
      || (refit && scan.refitEC !== null && Math.abs(live.ec - scan.refitEC) >= 1e-7)) {
    throw new Error(scan.label + ' does not reproduce the saved EC calibration')
  }
  return { scan, saved, live, maxDiff, fit }
}
export type ScanResult = ReturnType<typeof compareScan>
