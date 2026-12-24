import type { EncodedTrace, NativeSite } from './spartan'
import type { RawScan } from './publicPmf'
import type { FilterRow } from './types'
import { baseFilterId } from './filterId.ts'

/** A public scan before its spectrum is read. */
export type ScanFile = Omit<RawScan, 'y'> & { file: string; trace: EncodedTrace }

/** The scans the study's rule keeps: laboratory QC code 1 with no invalid point. */
export function publicScans(site: NativeSite, rows: FilterRow[]): ScanFile[] {
  const byId = new Map(rows.map(r => [r.id, r]))
  return Object.values(site.spectra).flatMap(({ file, analyses }) => analyses.flatMap(a => {
    if (a.qc !== '1' || a.invalid_points || !a.series) return []
    const volume = byId.get(baseFilterId(a.filter_id))?.['Sampled volume']
    return [{ id: a.filter_id, type: a.filter_type, date: a.date, volume: typeof volume === 'number' ? volume : null,
      first: a.first, last: a.last, file, trace: a.series.raw }]
  }))
}
