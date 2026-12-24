import { useMemo } from 'react'
import { scaleQuantize } from 'd3'
import { ChartFrame, Empty, Segmented } from '@/components/ChartFrame'
import { HeatMatrix } from '@/components/HeatMatrix'
import { useFitHeight } from '@/lib/chartFit'
import { useColourScheme } from '@/lib/colourSchemes'
import { useHighlightActions } from '@/lib/highlight'
import { useSearchParam } from '@/lib/url'
import { useFixedPmf, useProjectedRows } from '@/lib/fixedPmfSession'
import { within } from '@/lib/fixedPmf'
import { median } from '@/lib/stats'
import { pct } from '@/lib/format'
import type { FilterRow } from '@/lib/types'

export function FixedCoverage({ rows }: { rows: FilterRow[] }) {
  const { mode, run, limit, weight } = useFixedPmf()
  const eligible = useProjectedRows(rows)
  const height = useFitHeight()
  const { pinnedId, setPinned } = useHighlightActions()
  const [group, setGroup] = useSearchParam<'All eligible' | 'Outside reference'>('fixed.cohort', 'All eligible', ['All eligible', 'Outside reference'])
  const palette = useColourScheme('fixedcoverage', 'sequential', 'Blues')
  const color = useMemo(() => scaleQuantize<string>().domain([0, 1]).range(palette.stops), [palette.stops.join()])
  const { sites, years, cells } = useMemo(() => {
    const subset = eligible.filter(s => group === 'All eligible' || !s.sample.ref)
    const sites = [...new Set(subset.map(s => s.row.site))].sort()
    const years = [...new Set(subset.map(s => s.row.date.slice(0, 4)))].sort().concat('All')
    const cells = sites.map(site => years.map(year => {
      const list = subset.filter(({ row }) => row.site === site && (year === 'All' || row.date.startsWith(year)))
      if (!list.length) return null
      const count = list.filter(({ sample }) => within(sample.fits[mode], limit)).length
      const middle = median(list.map(s => s.sample.fits[mode].residual))
      const distance = (s: typeof list[number]) => Math.abs((s.sample.fits[mode].residual ?? Infinity) - middle)
      const nearest = list.reduce((a, b) => distance(a) <= distance(b) ? a : b)
      return { value: count / list.length, id: nearest.row.id,
        tip: [site + ' · ' + year, count + ' of ' + list.length + ' within limit',
          pct(middle, 2) + ' median residual', 'Pin ' + nearest.sample.id] }
    }))
    return { sites, years, cells }
  }, [eligible, group, mode, limit])
  const selected = eligible.find(s => s.row.id === pinnedId)?.row.site
  return <ChartFrame id="fixedcoverage" title="Fixed PMF coverage by site and year"
    subtitle="A close reconstruction indicates spectral resemblance. Check the sample count before comparing sites or years."
    controls={<Segmented label="Filters" value={group} options={['All eligible', 'Outside reference'] as const} onChange={setGroup} />}>
    {!sites.length ? <Empty>{run ? 'No eligible spectra in this selection.' : 'Open a file in Fixed PMF profiles first.'}</Empty> : <>
      <p className="chart-note">{weight} weights · {pct(limit, 2)} residual limit · Select a cell to pin the filter nearest its median residual. Gray cells have no observations.</p>
      <HeatMatrix rows={sites} columns={years} keyboard center color={color} maxLabelWidth={185}
        cellWidth={[55, 140]} cellHeight={height ? Math.max(18, Math.min(34, (height - 100) / sites.length)) : 26}
        gap={2} radius={2} rowLabelAlign="start" pinRowLabels selectedRow={selected ? sites.indexOf(selected) : null}
        format={v => pct(v)} cell={(i, j) => cells[i][j]}
        onCell={(i, j) => { const c = cells[i][j]; if (c) setPinned(c.id) }}
        legend={{ scheme: palette.scheme, label: 'Within limit', width: 180, ticks: 5, format: v => pct(v) }} />
    </>}
  </ChartFrame>
}
