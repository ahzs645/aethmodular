import { useMemo } from 'react'
import { scaleQuantize } from 'd3'
import { ChartFrame, Empty, Segmented } from '@/components/ChartFrame'
import { HeatMatrix } from '@/components/HeatMatrix'
import { useFitHeight } from '@/lib/chartFit'
import { useColourScheme } from '@/lib/colourSchemes'
import { baseFilterId, useHighlightActions } from '@/lib/highlight'
import { useSearchParam } from '@/lib/url'
import { useFixedPmf, useProjectedRows } from '@/lib/fixedPmfSession'
import { usePmfDisplay } from '@/components/PmfSpectrumTools'
import { usePmfSites } from '@/lib/pmfSites'
import { TileSettings } from './PmfArea'
import { bandErrors, bands, within } from '@/lib/fixedPmf'
import { median } from '@/lib/stats'
import { pct } from '@/lib/format'
import type { FilterRow } from '@/lib/types'

export function FixedCoverage({ rows, onInspect }: { rows: FilterRow[]; onInspect?: () => void }) {
  const [map, setMap] = useSearchParam<'By year' | 'By band'>('fixed.map', 'By year', ['By year', 'By band'])
  const byBand = !!onInspect && map === 'By band'
  // the spectrum's own setter, which clears a zoom left over from another band
  const { setWindow } = usePmfDisplay('fixedprofiles', false)
  const { name: siteName } = usePmfSites()
  const [, setView] = useSearchParam<string>('fixed.view', 'Profiles', ['Profiles', 'Reconstruction', 'Weights'])
  const { mode, run, limit, modes } = useFixedPmf()
  const weight = mode ? run?.alternative : modes[0]
  const eligible = useProjectedRows(rows)
  const height = useFitHeight()
  const { pinnedId, setPinned } = useHighlightActions()
  const [group, setGroup] = useSearchParam<'All eligible' | 'Outside reference'>('fixed.cohort', 'All eligible', ['All eligible', 'Outside reference'])
  const palette = useColourScheme('fixedcoverage', 'sequential', 'Blues')
  const color = useMemo(() => scaleQuantize<string>().domain([0, 1]).range(palette.stops), [palette.stops.join()])
  const subset = useMemo(() => eligible.filter(s => group === 'All eligible' || !s.sample.ref)
    .map(s => ({ ...s, site: siteName(s.row.code), errors: byBand && run ? bandErrors(run, s.sample, mode) : null })), [eligible, group, byBand, run, mode, siteName])
  const { sites, columns, cells } = useMemo(() => {
    const sites = [...new Set(subset.map(s => s.site))].sort()
    const columns = byBand ? bands : [...new Set(subset.map(s => s.row.date.slice(0, 4)))].sort().concat('All')
    const cells = sites.map(site => columns.map((col, j) => {
      const metric = (s: typeof subset[number]) => byBand ? s.errors?.[j] ?? null : s.sample.fits[mode].residual
      const list = subset.filter(s => s.site === site &&
        (byBand ? metric(s) !== null : col === 'All' || s.row.date.startsWith(col)))
      if (!list.length) return null
      const count = list.filter(({ sample }) => within(sample.fits[mode], limit)).length
      const middle = median(list.map(metric))
      const distance = (s: typeof list[number]) => Math.abs((metric(s) ?? Infinity) - middle)
      const nearest = list.reduce((a, b) => distance(a) <= distance(b) ? a : b)
      if (byBand) return { value: middle, id: nearest.row.id,
        tip: [site + ' · ' + col, pct(middle, 1) + ' of squared error · ' + list.length + ' filters', 'Inspect ' + nearest.sample.id] }
      return { value: count / list.length, id: nearest.row.id,
        tip: [site + ' · ' + col, count + ' of ' + list.length + ' within limit',
          pct(middle, 2) + ' median residual', 'Pin ' + nearest.sample.id] }
    }))
    return { sites, columns, cells }
  }, [subset, byBand, mode, limit])
  const selected = subset.find(s => s.row.id === baseFilterId(pinnedId ?? ''))?.site
  return <ChartFrame id="fixedcoverage" title="Fixed PMF coverage and residuals by site"
    subtitle="A close reconstruction indicates spectral resemblance. Check the sample count before comparing sites or years."
    controls={<>{onInspect && <Segmented label="Map" value={map} options={['By year', 'By band'] as const} onChange={setMap} />}
      <Segmented label="Filters" value={group} options={['All eligible', 'Outside reference'] as const} onChange={setGroup} />
      <TileSettings /></>}>
    {!sites.length ? <Empty>{run ? 'No eligible spectra in this selection.' : 'Choose Use public Addis scans, or open a private .pmf file to score its filters.'}</Empty> : <>
      {byBand ? <p className="chart-note">{weight} weights · Median share of each scan’s squared error in the band. Bands differ in width and cover part of the spectrum. Gray cells have no usable errors. Select a cell to inspect a typical reconstruction.</p>
        : <p className="chart-note">{weight} weights · {pct(limit, 2)} residual limit · Select a cell to pin the filter nearest its median residual. Gray cells have no observations.</p>}
      <HeatMatrix rows={sites} columns={columns} keyboard center color={color} maxLabelWidth={185}
        cellWidth={[55, 140]} cellHeight={height ? Math.max(18, Math.min(34, (height - 100) / sites.length)) : 26}
        gap={2} radius={2} rowLabelAlign="start" pinRowLabels selectedRow={selected ? sites.indexOf(selected) : null}
        format={v => pct(v)} cell={(i, j) => cells[i][j]}
        onCell={(i, j) => {
          const c = cells[i][j]
          if (!c) return
          setPinned(c.id)
          if (byBand) { setView('Reconstruction'); setWindow(columns[j]) }
          onInspect?.()
        }}
        legend={{ scheme: palette.scheme, label: byBand ? 'Squared error share' : 'Within limit', width: 180, ticks: 5, format: v => pct(v) }} />
    </>}
  </ChartFrame>
}
