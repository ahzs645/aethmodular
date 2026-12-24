import { memo, useMemo } from 'react'
import { Empty } from '@/components/ChartFrame'
import { ColorLegend } from '@/components/ColorLegend'
import { ScatterPlot, type ScatterPoint } from '@/components/ScatterPlot'
import { useColourScheme, valueScale } from '@/lib/colourSchemes'
import { parseCohort, selectCohort } from '@/lib/dashboardCohort'
import { useDashboardDetails } from '@/lib/dashboardDetails'
import { useDashboardTV } from '@/lib/chartFit'
import { f2, f3 } from '@/lib/format'
import { useExclusionSplit, useMarkedPoints } from '@/lib/markedRows'
import { comparisonFields, matchedFilters, PM_MASS } from '@/lib/siteCards'
import { pearson } from '@/lib/stats'
import { baseUnit, withUnit } from '@/lib/theme'
import type { FilterRow, MetaFile } from '@/lib/types'
import { useSearchParam } from '@/lib/url'
import { HIPS_BC, HIPS_TAU } from '@/lib/viewFields'

/** One point per filter with all three measurements, even when the table uses independent counts. */
export const NetworkComparison = memo(function NetworkComparison({ rows, meta, ecField, mac, hipsIds }: {
  rows: FilterRow[]; meta: MetaFile; ecField: string; mac?: number; hipsIds?: ReadonlySet<string>
}) {
  const details = useDashboardDetails()
  const tv = useDashboardTV()
  const colours = useColourScheme('map.pm', 'sequential')
  const [cohort] = useSearchParam('cohort', '')
  const excluded = useMarkedPoints(marked => selectCohort(marked, marked, parseCohort(cohort)), [cohort])
  const matched = useMemo(() => matchedFilters(rows.concat(excluded), ecField), [rows, excluded, ecField])
  const { counted } = useExclusionSplit(matched, r => r.id)
  const units = meta.field_units
  const { scale, points, r2, sites } = useMemo(() => {
    const scale = valueScale(counted.map(r => r[PM_MASS] as number), colours.stops)
    const correlation = pearson(counted.map(r => r[HIPS_BC] as number), counted.map(r => r[ecField] as number))
    const points = matched.map((r): ScatterPoint => {
      const state = hipsIds?.has(r.id) ? 'linearised' : 'measured'
      const x = r[HIPS_BC] as number, y = r[ecField] as number, pm = r[PM_MASS] as number
      const fields: [string, string][] = [
        [withUnit(ecField, units), f3(y)], [`HIPS BC (${state})`, f3(x)], [withUnit(PM_MASS, units), f2(pm)],
      ]
      if (typeof r[HIPS_TAU] === 'number') fields.push(['Measured τ', f3(r[HIPS_TAU])])
      return { x, y, color: scale(pm), r: 3.3, id: r.id, site: r.site,
        rec: { id: r.id, site: r.site, date: r.date, source: 'FTIR vs HIPS', fields },
        tip: [`${r.site} · ${r.date} · ${r.id}`, ...fields.map(([label, value]) => `${label} · ${value}`)] }
    })
    return { scale, points, r2: correlation == null ? null : correlation ** 2, sites: new Set(counted.map(r => r.code)).size }
  }, [counted, matched, ecField, hipsIds, units, colours.stops.join()])
  if (!counted.length) return <Empty>No filters with PM₂.₅ mass, FTIR EC and HIPS BC together. Try a wider selection.</Empty>
  const note = `Each point represents one filter with all three values. HIPS BC is optical absorption divided by MAC${mac ? ' (' + mac + ' m²/g)' : ''}. R² describes their association across filters.`
  const label = `${counted.length.toLocaleString()} matched filters · ${sites} sites`
  return <div className="network-comparison">
    <div className="network-pairs" title={note}>
      {tv ? <span>{label}</span> : <button type="button" className="pill-link" disabled={!details} onClick={() => details?.({
        title: 'FTIR vs HIPS · matched filters', rows: counted, fields: [...comparisonFields(ecField), HIPS_TAU], note,
      })}>{label}</button>}
      <strong>R² {f3(r2)}</strong>
      <span>HIPS BC = Fabs / MAC{mac && ` (${mac} m²/g)`}</span>
    </div>
    <ScatterPlot points={points} swap="map.carbon" height={400} minSide={130} density="standard" note="mark"
      xLabel={withUnit(HIPS_BC, { [HIPS_BC]: baseUnit(units[HIPS_BC]) })} yLabel={withUnit(ecField, units)} />
    <div className="legend" data-tv="hide"><ColorLegend scale={scale} scheme={colours.scheme} label={withUnit(PM_MASS, units)} note="2nd–98th percentile color range" /></div>
  </div>
})
