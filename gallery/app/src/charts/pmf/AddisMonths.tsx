import { useMemo } from 'react'
import { scaleQuantize } from 'd3'
import { ChartFrame } from '@/components/ChartFrame'
import { ChartGuide } from '@/components/ChartGuide'
import { DataTable } from '@/components/DataTable'
import { HeatMatrix } from '@/components/HeatMatrix'
import { addisMonthFilters, addisMonths } from '@/lib/addisMonths'
import { useColourScheme } from '@/lib/colourSchemes'
import { fmt } from '@/lib/format'
import { spearman } from '@/lib/stats'
import { smokeMonths } from '@/lib/woodSmoke'

const columns = smokeMonths.map(m => ({ key: m, label: m, short: m[0] }))
const marker = addisMonths[0].values
const rows = addisMonths.map(r => ({ ...r, top: Math.max(...r.values), rho: spearman(marker, r.values)! }))

/** The monthly pattern of an earlier Addis study with a real wood smoke tracer, beside our factors. */
export function AddisMonths() {
  const palette = useColourScheme('addismonths', 'sequential', 'Blues')
  const color = useMemo(() => scaleQuantize<string>().domain([0, 100]).range(palette.stops), [palette.stops.join()])
  return <ChartFrame id="addismonths" title="Do our Addis months match an earlier study?" source="gallery/app/src/charts/pmf/AddisMonths.tsx"
    subtitle="Levoglucosan, a tracer of wood smoke, and source estimates for 2015–16 beside our factors, by calendar month"
    provenance="Tefera et al. (2021), doi.org/10.3390/ijerph182111608, Figure 1a and Table S2a. Our rows: gallery/app/src/lib/addisMonths.ts.">
    <div className="frame-controls">
      <strong>Both studies peak in the wet months. Vehicles do too, so the season alone cannot tell wood from traffic.</strong>
      <ChartGuide trigger="What is compared" heading="Two studies of Addis Ababa">
        <p>Burning wood makes levoglucosan. An earlier study measured it in central Addis from November 2015 to November 2016. We read its monthly values off a figure, so they are approximate.</p>
        <p>Colour is each month as a percent of that row’s highest month. The numbers in the cells keep their own units.</p>
        <p>“Rank r” says how well the order of the 12 months matches levoglucosan. The lignin peak matches best of our rows and Charcoal less well than Wood Burning. With 12 months, differences between these values are weak evidence.</p>
        <p>The study’s biomass estimate follows levoglucosan exactly in rank, so the two are not independent.</p>
        <p>Our filters are from another place and from December 2022 to March 2026. Fuel use and weather may have changed.</p>
        <p>No levoglucosan has been measured on our filters as far as we know. A few such measurements would test the names of the Wood and Charcoal factors directly.</p>
      </ChartGuide>
    </div>
    <HeatMatrix ariaLabel="Monthly levels at Addis in two studies, each as a percent of its highest month" columns={columns} color={color} keyboard center
      rows={rows.map(r => ({ key: r.key, label: r.label, group: r.study }))} groupGap={22} groupLabels maxLabelWidth={170} cellWidth={[34, 62]} cellHeight={26} gap={2} radius={2}
      rowLabelAlign="start" pinRowLabels colLabels="fit" extraColumns={[{ key: 'rho', header: 'Rank r', side: 'right', text: i => i ? fmt(rows[i].rho, 2) : '' }]}
      cell={(i, j) => {
        const r = rows[i], v = r.values[j]
        return { value: 100 * v / r.top, label: v.toFixed(r.digits), tip: [r.label + ' · ' + smokeMonths[j], v.toFixed(r.digits) + ' ' + r.unit, fmt(100 * v / r.top, 0) + ' % of its highest month',
          r.study === 'Our filters' ? addisMonthFilters[j] + ' filters' : 'November 2015 to November 2016'] }
      }}
      legend={{ scheme: palette.scheme, label: 'Percent of the row’s highest month', width: 190, ticks: 5, format: v => String(v) }} />
    <p className="chart-note">“Sea Salt Mixed” behaves like mineral dust.</p>
    <DataTable rows={rows} rowKey={r => r.key} columns={[
      { key: 'study', label: 'Study', value: r => r.study }, { key: 'row', label: 'Measure', value: r => r.label }, { key: 'unit', label: 'Unit', value: r => r.unit },
      { key: 'rho', label: 'Rank r with levoglucosan', num: true, value: r => r.key === 'levoglucosan' ? '–' : fmt(r.rho, 2) },
    ]} />
  </ChartFrame>
}
