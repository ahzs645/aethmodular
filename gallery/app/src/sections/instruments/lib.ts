/**
 * The aethalometer data (gallery/data/export_aethalometer.py): per-filter values merged into the rows
 * as fields ("IR BCc (aethalometer)" …), the daily bins per site, and the site list. Loaded only by the
 * Instruments section, so a public build that leaves the section out never fetches it.
 */
import { useMemo } from 'react'
import { codesOf, keyOf, loadJson, useExport, useLoaded } from '@/lib/data'
import type { SectionFields } from '../types'

export const AETH_GROUP = 'Aethalometer (sampling window)'

export interface AethIndex {
  source: string; note: string
  fields: string[]; field_units: Record<string, string>; count_fields: string[]
  /** site code -> filters with values */
  sites: Record<string, number>
}
export interface AethFilters {
  rows: Record<string, (number | null)[]>
  /** id -> [overlap hours, daily bins] */
  counts: Record<string, [number, number]>
}
/** daily/<CODE>.json: one entry per 24 h bin, labelled at its start (local) */
export interface AethDaily {
  start: string[]
  flow: (string | null)[]
  UV: (number | null)[]; Blue: (number | null)[]; Green: (number | null)[]; Red: (number | null)[]; IR: (number | null)[]
  IR_smoothed: (number | null)[]
  AAE_UV_IR: (number | null)[]; AAE_Blue_IR: (number | null)[]
  Red_babs: (number | null)[]
  coverage: (number | null)[]
}
export interface AethSite {
  site: string; file: string; bins: number; first: string; last: string
  bin_start_hours: Record<string, number>; matched_filters: number; coverage_field: boolean
}
export interface AethSites { source: string; note: string; sites: Record<string, AethSite> }

/**
 * Addis is one MA350 (MA350-0238) exported as two daily files: the Jacros file (its whole record, Apr 2022 to
 * Jun 2025) and the older Addis file, whose 515 days are all in the Jacros file with the same values. Every page
 * reads Addis from the Jacros file, so it is listed once.
 */
const ADDIS_RECORD = 'ETAD-JACROS'

/** a site's daily bins (Addis: its whole record) */
export const loadAethDaily = (code: string) => loadJson<AethDaily>(`aethalometer/daily/${code === 'ETAD' ? ADDIS_RECORD : code}.json`)

/** the instruments, one per site; Addis's entry describes its whole record, with the filters matched to it as exported */
export function useAethSites(): AethSites | null | undefined {
  const index = useExport<AethSites>('aethalometer/sites.json').data
  return useMemo(() => {
    const { [ADDIS_RECORD]: record, ...sites } = index?.sites ?? {}
    if (!index || !record) return index
    return { ...index, sites: { ...sites, ETAD: { ...record, site: sites.ETAD?.site ?? record.site, matched_filters: sites.ETAD?.matched_filters ?? record.matched_filters } } }
  }, [index])
}

/** the per-filter fields for the sites in view (the useWeather / useAeronet pattern) */
export function useAethFields(codes: readonly string[]): (SectionFields & { counts: AethFilters['counts'] }) | null {
  const index = useExport<AethIndex>('aethalometer/index.json').data
  const key = index ? keyOf(codes.filter((c) => index.sites[c])) : null
  // optional, like the weather: while newly picked sites load, the previous fields stay
  return useLoaded(key, () => Promise.all(codesOf(key!).map((c) => loadJson<AethFilters>(`aethalometer/filters/${c}.json`)))
    .then((parts) => ({ group: AETH_GROUP, fields: index!.fields, field_units: index!.field_units,
      rows: Object.assign({}, ...parts.map((p) => p.rows)), counts: Object.assign({}, ...parts.map((p) => p.counts)) })), { keep: true }).data
}
