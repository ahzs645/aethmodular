import { useMemo } from 'react'
import * as d3 from 'd3'
import { ChartFrame, Empty } from '@/components/ChartFrame'
import { SweepPlot, type SweepSeries } from '@/components/SweepPlot'
import { FieldSelect } from '@/components/FieldSelect'
import { Legend, useLegend } from '@/components/Legend'
import { ScrubField } from '@/components/ScrubField'
import { useFitHeight } from '@/lib/chartFit'
import { useChartOptions } from '@/lib/chartOptions'
import { fmt } from '@/lib/stats'
import { withUnit } from '@/lib/theme'
import { useSearchParam } from '@/lib/url'
import { speedBins } from '@/lib/windRose'
import type { FilterRow, MetaFile } from '@/lib/types'

/** a bin's median is drawn from this many filters (its IQR from 4, lib/windRose speedBins) */
const MIN_N = 3

/**
 * The measurement by wind speed: each filter's window-mean speed binned (0.5 m/s by default), the
 * median and interquartile range of the filters in each bin, one line per site. Dilution reads as
 * a falling line: stronger wind, more mixing, lower concentration; a rising one points at a source
 * the wind brings in (or resuspended dust).
 */
export function WindSpeedConcentration({ rows, meta, field, wspdField, pickField = true, id = 'weather-wind-speed', title = 'The measurement by wind speed — dilution or transport' }: {
  rows: FilterRow[]; meta: MetaFile
  /** the tab's measurement: the chart starts on it until the reader picks another */
  field: string
  /** the window-mean wind speed field (ERA5 or the station) */
  wspdField: string
  /** false in a Dashboard tile, whose own picker sets `field` */
  pickField?: boolean
  id?: string; title?: string
}) {
  const height = useFitHeight() ?? 360
  const [own, setOwn] = useSearchParam<string>(`${id}.field`, field)
  const f = pickField ? own : field
  const [binParam, setBin] = useSearchParam<string>(`${id}.bin`, '0.5')
  const bin = Math.min(2, Math.max(0.25, Number(binParam) || 0.5))
  const lg = useLegend()
  // the options and when each applies (lib/chartOptions)
  const o = useChartOptions(id, [
    { key: 'field', when: () => pickField, node: () => <FieldSelect label="Measurement" value={own} meta={meta} onChange={setOwn} ratios={false} /> },
    { key: 'bin', node: () => <span className="control" title="Width of each wind-speed bin">Bin
      <ScrubField label="Wind-speed bin width" value={bin} onChange={(v) => setBin(String(Math.round(v * 4) / 4))} min={0.25} max={2} step={0.25} unit="m/s" width={96} /></span> },
    { key: 'bands', label: 'IQR bands', toggle: true, default: true },
  ])
  const bands = o.values.bands as boolean

  const allSeries = useMemo(() => meta.sites.map((s) => {
    const pts = rows.filter((r) => r.site === s.name && typeof r[f] === 'number' && typeof r[wspdField] === 'number')
      .map((r) => ({ speed: r[wspdField] as number, value: r[f] as number }))
    return { name: s.name, color: s.color, n: pts.length, bins: speedBins(pts, bin) }
  }).filter((s) => s.bins.some(b => b.n >= MIN_N)), [rows, meta.sites, f, wspdField, bin])
  const visible = allSeries.filter(s => lg.show(s.name))
  const series: SweepSeries[] = visible.map(s => ({
    id: s.name, label: s.name, site: s.name, group: s.name, color: s.color, marks: true, r: 3.6,
    curve: 'monotone', gaps: true, width: 2.4, interval: bands ? 'band' : 'none', fill: 0.18,
    points: s.bins.map(b => ({
      x: (b.lo + b.hi) / 2, y: b.n >= MIN_N ? b.median : null, lo: b.q1, hi: b.q3,
      tip: [`${s.name} · ${fmt(b.lo, 2)}–${fmt(b.hi, 2)} m/s`, `median = ${fmt(b.median)}`,
        b.q1 !== null ? `IQR ${fmt(b.q1)} – ${fmt(b.q3)}` : 'IQR n/a (n<4)', `n = ${b.n}`],
    })),
  }))
  const bins = visible.flatMap(s => s.bins.filter(b => b.n >= MIN_N))
  const xDomain = d3.scaleLinear().domain([0, d3.max(bins, b => b.hi) ?? 4]).nice().domain() as [number, number]
  const bottom = d3.min(bins, b => (bands ? b.q1 : null) ?? b.median)
  const top = d3.max(bins, b => (bands ? b.q3 : null) ?? b.median)
  const yDomain = d3.scaleLinear().domain([Math.min(0, bottom ?? 0), Math.max(0, (top ?? 1) * 1.08) || 1]).nice().domain() as [number, number]

  return (
    <ChartFrame id={id} title={title}
      subtitle={`${f} against each filter's mean wind speed over its sampling window (${wspdField}), in ${bin} m/s bins. A site’s median requires at least ${MIN_N} filters per bin. Its shaded interquartile range requires at least 4. Gaps mark bins below each minimum.`}
      provenance="openair polarPlot's speed axis, one dimension · meteorology_source_interaction §2"
      controls={o.controls()}>
      <div className="chart-wrap">
        {series.length ? <SweepPlot series={series} height={height} xDomain={xDomain} yDomain={yDomain} dim={lg.dim}
          xLabel={withUnit(wspdField, { [wspdField]: 'm/s' })} yLabel={withUnit(f, meta.field_units)} /> :
          <Empty>{allSeries.length ? 'Select a site in the legend to show its measurements.' :
            `No site has a wind-speed bin with at least ${MIN_N} paired measurements of ${f} and ${wspdField}.`}</Empty>}
        <Legend items={allSeries.map((s) => ({ label: s.name, color: s.color, shape: 'line' as const, detail: `n = ${s.n}` }))}
          {...lg.props} />
      </div>
    </ChartFrame>
  )
}
