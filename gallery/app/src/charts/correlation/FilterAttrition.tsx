import { useMemo } from 'react'
import { BarRows, type BarRow } from '@/components/BarRows'
import { ChartFrame, Empty, Note } from '@/components/ChartFrame'
import { Legend, useLegend } from '@/components/Legend'
import { attrition, type AttritionCut } from '@/lib/attrition'
import { useFilterEdits } from '@/lib/filterEdits'
import { useFrameHeight } from '@/lib/chartFit'
import { chemText, pct } from '@/lib/format'
import { useMarkReason } from '@/lib/markedRows'
import { siteColor } from '@/lib/siteColours'
import { INK } from '@/lib/theme'
import type { FilterRow, MetaFile } from '@/lib/types'

/** past this many sites the bars are one colour: a stack of forty slivers cannot be read */
const MAX_STACKED = 8
const measured = (r: FilterRow, f: string) => typeof r[f] === 'number' && Number.isFinite(r[f] as number)

/**
 * Where the filters went: every filter at the picked sites, then what each Samples setting and each of the crossplot's
 * two measurements takes away, down to the filters its fit is computed on. A funnel (billboard.js draws one tapered)
 * as bars from one zero, so the lengths compare. The coverage heat map beside it says when the pair was measured; this
 * says why the rest are not in the plot.
 *
 * `rows` are the picked sites' filters before any cut and `cuts` the page's own filters in order (App `attritionCuts`),
 * so what is left before the measurements is exactly what every other chart on the page receives.
 */
export function FilterAttrition({ rows, cuts, meta, xField, yField }: {
  rows: FilterRow[]; cuts: AttritionCut<FilterRow>[]; meta: MetaFile; xField: string; yField: string
}) {
  const edits = useFilterEdits()
  const reasonOf = useMarkReason()
  const lg = useLegend()
  const [fit, onFit] = useFrameHeight()
  const sites = useMemo(() => [...new Set(rows.map((r) => r.site))], [rows])
  const stacked = sites.length <= MAX_STACKED
  const steps = useMemo(() => attrition(lg.hidden.size ? rows.filter((r) => !lg.hidden.has(r.site)) : rows, [
    ...cuts,
    { key: 'x', label: `with ${xField}`, keep: (r) => measured(r, xField), always: true },
    ...(xField === yField ? [] : [{ key: 'y', label: `and with ${yField}`, keep: (r: FilterRow) => measured(r, yField), always: true }]),
  ], { key: 'all', label: 'at the picked sites' }), [rows, cuts, xField, yField, lg.hidden])

  const start = steps[0].kept.length, end = steps[steps.length - 1].kept.length
  const list = (key: string) => {
    const step = steps.find((s) => s.key === key)
    if (step?.lost.length) edits.openGroup({ title: `Not ${step.label}`, ids: step.lost.map((r) => r.id), fields: [xField, yField] })
  }
  const bars: BarRow[] = steps.map((s) => {
    const count = (list: FilterRow[], site: string) => list.reduce((n, r) => n + (r.site === site ? 1 : 0), 0)
    const kept = stacked
      ? sites.filter((site) => !lg.hidden.has(site)).map((site) => ({ key: site, value: count(s.kept, site), color: siteColor(meta, site), opacity: 0.85 * lg.dim(site), lost: count(s.lost, site) }))
      : [{ key: 'kept', value: s.kept.length, color: INK.accent, opacity: 0.75, lost: s.lost.length }]
    // the commonest reasons, where a filter carries one (the export's exclusions, a hand exclusion's note)
    const reasons = new Map<string, number>()
    for (const r of s.lost) { const why = reasonOf(r.id); if (why) reasons.set(why, (reasons.get(why) ?? 0) + 1) }
    const why = [...reasons].sort((a, b) => b[1] - a[1]).slice(0, 4).map(([w, n]) => `${n} ${w}`)
    // the first measurement takes the blame for filters that lack both, so its bar says how many those are
    const both = s.key === 'x' && xField !== yField ? s.lost.filter((r) => !measured(r, yField)).length : 0
    const tip = [`${s.kept.length} of ${start} filters ${chemText(s.label)}`,
      ...(s.lost.length ? [`${s.lost.length} removed here`, ...(stacked ? kept.filter((k) => k.lost).map((k) => `${k.key}: ${k.lost}`) : []), ...why, ...(both ? [`${both} of them have no ${chemText(yField)} either`] : []), 'click to list the removed ones'] : [])]
    return { key: s.key, label: s.label, tip, valueLabel: String(s.kept.length), note: s.lost.length ? `\u2212${s.lost.length}` : undefined,
      segments: [...kept.map(({ key, value, color, opacity }) => ({ key, value, color, opacity })), { key: 'lost', value: s.lost.length, color: INK.grid, opacity: 0.8 }] }
  })

  // the height a tile or the single-chart view gives, less the axis and legend; rows past 48 px read as blocks
  const rowH = fit === null ? 28 : Math.max(22, Math.min(48, Math.floor((fit - 90) / bars.length)))

  return (
    <ChartFrame
      id="attrition" onFit={onFit}
      title="Where the filters went — from every filter to the fit"
      subtitle="Each bar is what is left after one more condition, in the order the gallery applies them; the grey end is what that condition removed. A filter is counted out once, at the first condition it fails. Conditions that remove nothing are not listed. Click a bar to list the filters it removed."
      provenance="the Samples settings and the crossplot's two measurements, counted in order"
    >
      {start === 0 ? <Empty>No filters at the picked sites.</Empty> : <>
        <BarRows rows={bars} rowHeight={rowH} barHeight={rowH - 10} labelSize={12} domain={[0, start]} format={(v) => String(Math.round(v))} axis={{ label: 'Filters' }}
          onRow={(r) => list(r.key)} />
        {stacked && sites.length > 1 && <Legend items={sites.map((s) => ({ label: s, color: siteColor(meta, s), shape: 'square' as const }))} {...lg.props} />}
        <Note>{end} of {start} filters ({pct(end / start)}) carry {chemText(xField === yField ? xField : `both ${xField} and ${yField}`)} and are in the fit.</Note>
      </>}
    </ChartFrame>
  )
}
