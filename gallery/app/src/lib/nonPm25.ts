import { baseFilterId } from '@/lib/filterId'

/**
 * Physical filters that are PM10, not PM2.5 (gallery/data/export_spartan_network.py write_non_pm25): the AQRC
 * database and the public SPARTAN files where they agree, the sampling record where they do not (`why` says how
 * each of those was settled). Every such filter is excluded like ETAD-0248 wherever a page has it, whether or not it
 * has a gallery row; Filters → excluded: Include brings them back. Rebuilt with each network export.
 */
export interface NonPm25 {
  ids: Readonly<Record<string, string>>
  why: Readonly<Record<string, string>>
}
export const NO_NON_PM25: NonPm25 = { ids: {}, why: {} }

/** the exclusion reason for a PM10 filter, or null for every other filter */
export function nonPm25Reason(id: string, list: NonPm25 | null | undefined): string | null {
  const base = baseFilterId(id)
  const type = list?.ids[base]
  if (!type) return null
  const why = list?.why[base]
  return `${type} filter, not PM2.5: outside every PM2.5 comparison (${why ?? 'AQRC database and the public SPARTAN files'})`
}

/** rows with every PM10 filter marked excluded; a row the export already excludes keeps its own reason */
export function markNonPm25<R extends { id: string; excluded?: boolean | null; exclusion_reason?: string | null }>(rows: readonly R[], list: NonPm25 | null | undefined): R[] {
  if (!list || !Object.keys(list.ids).length) return rows as R[]
  return rows.map((r) => {
    if (r.excluded) return r
    const reason = nonPm25Reason(r.id, list)
    return reason ? { ...r, excluded: true, exclusion_reason: reason } : r
  })
}
