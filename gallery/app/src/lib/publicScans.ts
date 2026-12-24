import type { EncodedTrace, NativeAnalysis, NativeSite } from './spartan'
import type { FilterRow } from './types'
import { baseFilterId } from './filterId.ts'
import { decodeTrace } from './spartan.ts'

export type Status = 'eligible' | 'blank' | 'excluded' | 'held'
/** One physical filter with the study's decision on it. `y` is its scan, null when the site's pack has none it can use. */
export interface SiteScan {
  id: string; type: string; date: string; volume: number | null; lot: string
  status: Status; reason: string
  /** The scan's own even grid: first and last wavenumber of its `total` points. `y` may stop early. */
  first: number; last: number; total: number; y: Float64Array | null
}
export const fewBlanks = 'fewer than two field blanks from its lot'
export const noVolume = 'no sampling date or volume'

/** Addis filters checked by hand in the study: a flat archived scan, and one that spans a hole in the laboratory record. */
const byHand: Record<string, string> = { 'ETAD-0037': 'flat archived scan', 'ETAD-0158': 'hole in the laboratory record' }

/** Header length, header, traces: gallery/data/export_spartan_scans.py. */
export function readPack(pack: ArrayBuffer): Map<string, Float64Array> {
  const length = new DataView(pack).getUint32(0, true)
  const header: Record<string, EncodedTrace> = JSON.parse(new TextDecoder().decode(new Uint8Array(pack, 4, length)))
  return new Map(Object.entries(header).map(([id, t]) => [id, decodeTrace(pack, { ...t, offset: t.offset + 4 + length })]))
}

/**
 * Which filters of a site the study uses, by the rules of src/pmf/intake.py and prepare.py: exactly one scan with
 * laboratory QC code 1, PM2.5, not flagged, dated, a positive volume, and two field blanks from the same filter lot.
 */
export function siteScans(site: NativeSite, rows: FilterRow[], pack: ArrayBuffer): SiteScan[] {
  const byId = new Map(rows.map(r => [r.id, r])), traces = readPack(pack)
  const filters = new Map<string, NativeAnalysis[]>()
  for (const { analyses } of Object.values(site.spectra)) for (const a of analyses) {
    filters.set(a.filter_id, [...filters.get(a.filter_id) ?? [], a])
  }
  const scans = [...filters.keys()].sort().map((id): SiteScan => {
    const all = filters.get(id)!, kept = all.filter(a => a.qc === '1'), a = kept[0] ?? all[0]
    const row = byId.get(baseFilterId(id)), volume = row?.['Sampled volume'], lot = a.lot?.trim() ?? ''
    const scan = { id, type: a.filter_type, date: a.date, volume: typeof volume === 'number' && volume > 0 ? volume : null, lot,
      first: a.first, last: a.last, total: a.n, y: kept.length === 1 ? traces.get(a.analysis_id) ?? null : null }
    const flagged = byHand[baseFilterId(id)] ?? (row?.excluded ? String(row.exclusion_reason ?? 'flagged in the filter list') : '')
    const [status, reason]: [Status, string] =
      kept.length !== 1 ? ['held', 'not exactly one accepted scan']
      : flagged ? ['excluded', flagged]
      : a.filter_type !== 'FB' && a.filter_type !== 'PM2.5' ? ['excluded', 'not PM2.5']
      : a.filter_type === 'PM2.5' && !(scan.date && scan.volume) ? ['held', noVolume]
      : !lot ? ['held', 'unknown filter lot']
      : !scan.y ? ['held', 'scan has invalid points']
      : [a.filter_type === 'FB' ? 'blank' : 'eligible', '']
    return { ...scan, status, reason }
  })
  const blanks = new Map<string, number>()
  for (const s of scans) if (s.status === 'blank') blanks.set(s.lot, (blanks.get(s.lot) ?? 0) + 1)
  return scans.map(s => s.status === 'eligible' && (blanks.get(s.lot) ?? 0) < 2 ? { ...s, status: 'held', reason: fewBlanks } : s)
}
