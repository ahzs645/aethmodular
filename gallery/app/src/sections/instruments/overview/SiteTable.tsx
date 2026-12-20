import { useMemo } from 'react'
import { ChartFrame, Empty } from '@/components/ChartFrame'
import { fmt } from '@/lib/format'
import { ExcludedNote } from '@/lib/markedRows'
import { SiteSummary } from '@/components/SiteSummary'
import type { MetaFile } from '@/lib/types'
import { SCREEN_TEXT, filterField, instColor, type Screen, type Series } from './data'
import { summarize } from './stats'

const COLS = ['bins', 'first', 'last', 'IR days', 'mean', 'median', 'SD', 'max', 'coverage %', 'filters', 'with aeth']

/**
 * One row per instrument: its daily record in the span and its IR BCc (Multi_Site_Analysis §7's
 * summary table and _Fixed §8's BC statistics). Clicking a site narrows the Filters panel's pick to it.
 */
export function SiteTable({ series, meta, screen, onSite }: { series: Series[]; meta: MetaFile; screen: Screen; onSite?: (code: string) => void }) {
  const table = useMemo(() => series.map((s) => {
    const ir = summarize(s.days.map((d) => d.bc.IR))
    const cov = summarize(s.days.map((d) => d.coverage))
    const field = filterField('IR')
    return {
      s, ir, cov,
      cells: [String(s.days.length), s.days[0]?.date ?? '—', s.days[s.days.length - 1]?.date ?? '—', String(ir?.n ?? 0),
        fmt(ir?.mean, 2), fmt(ir?.median, 2), fmt(ir?.sd, 2), fmt(ir?.max, 2), cov ? fmt(cov.mean, 0) : '—',
        String(s.rows.length), String(s.rows.filter((r) => typeof r[field] === 'number').length)],
    }
  }), [series])
  return (
    <ChartFrame id="aeth-overview-sites" title="Instruments compared — each daily record and its IR black carbon"
      subtitle={`Per instrument at the sites in view: its daily bins in the span (first and last bin start), the days with IR BCc and their mean, median, SD and maximum (µg/m³), the mean minute coverage (absent at Addis), the site's filters in view and how many carry an aethalometer value (the bins cover at least 12 h of the filter's window). BCc is corrected for filter loading at every site, but not the same way: Addis uses one fixed k (0.01185 at IR) because its flow split is off; Beijing and Delhi use each instrument's own two spots; JPL is close to a fixed k of 0.007 through 2022 and uses its two spots from 2023. Screen: ${SCREEN_TEXT[screen]}.${onSite ? ' Click a site to look at it alone.' : ''}`}
      provenance="Multi_Site_Analysis.ipynb §7 (summary statistics table); Multi_Site_Analysis_Fixed.ipynb §8 (BC statistics by site) · gallery/data/export_aethalometer.py">
      {!table.length ? <Empty>No instruments at the sites in view.</Empty> :
        <SiteSummary columns={COLS} rows={table.map(({ s, ir, cells }) => ({
          key: s.inst.code, site: s.inst.site, color: instColor(meta, s.inst), cells,
          onPick: onSite && (() => onSite(s.inst.code)),
          tip: [s.inst.label, `${s.inst.info.file}: ${s.bins} bins, ${s.inst.info.first} to ${s.inst.info.last}`,
            `bin start hours: ${Object.entries(s.inst.info.bin_start_hours).map(([hh, n]) => `${hh}:00 ×${n}`).join(', ')}`,
            ...(ir ? [`IR BCc 10–90 %: ${fmt(ir.q10, 2)}–${fmt(ir.q90, 2)} µg/m³`] : []), onSite ? 'click to look at this site alone' : ''].filter(Boolean),
        }))} />}
      <ExcludedNote of={(r) => series.some((s) => s.inst.site === r.site)} />
    </ChartFrame>
  )
}
