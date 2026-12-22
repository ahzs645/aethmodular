import { ChartFrame, Segmented } from '@/components/ChartFrame'
import { IntervalStrip } from '@/components/IntervalStrip'
import { fmt } from '@/lib/format'
import { INK } from '@/lib/theme'
import { useSearchParam } from '@/lib/url'

// Fixed report summaries. Do not attach these frequencies to a live configuration or a new split.
const membership = [
  { group: 'All Addis', mid: 76.3, lo: 55.2, hi: 94.2, core: 227, union: 1625 },
  { group: 'Dry', mid: 86, lo: 72.4, hi: 95, core: 341, union: 1139 },
  { group: 'Belg', mid: 78.7, lo: 59, hi: 91.2, core: 259, union: 1573 },
  { group: 'Kiremt', mid: 86.8, lo: 68.5, hi: 97.8, core: 344, union: 1152 },
]
const percent = (v: number) => fmt(v, 1) + ' %'

export function AnalogStability() {
  const [view, setView] = useSearchParam<string>('retention.view', 'Retention', ['Retention', 'Stable core'])
  const retention = view === 'Retention'
  return <ChartFrame id="analog-stability" title="Which analogs survive a change of months?"
    source="AnalogStability.tsx › AnalogStability" provenance="10 Sep 2026 · ann_weekly_2026-09-10/output/diagnostics_report.md · fixed historical selection"
    subtitle="Each of 200 draws resampled whole months with replacement and selected 500 IMPROVE filters again. The whiskers span the 5th to 95th percentiles. The stable core counts original filters selected in at least 80 % of draws. Selection was repeated without refitting PLS."
    controls={<Segmented label="Measure" options={['Retention', 'Stable core']} value={view} onChange={setView} />}>
    <p className="experiment-note">Sep 10 · 200 month resamples · original 500 per group. {retention
      ? 'Median retained and 5th–95th percentiles.' : 'Original filters chosen in at least 160 draws.'}</p>
    <IntervalStrip labelWidth={84} noteWidth={76} rowHeight={37}
      panels={[{ label: retention ? 'Retained (%)' : 'Filters', domain: retention ? [0, 100] : [0, 500], stems: !retention }]}
      blocks={[{ key: 'months', rows: membership.map(r => ({
        key: r.group, label: r.group, note: retention ? percent(r.mid) : r.core + '/500',
        marks: [[{ color: INK.accent, ...(retention ? { mid: r.mid, lo: r.lo, hi: r.hi } : { mid: r.core }) }]],
        tip: [r.group, percent(r.mid) + ' retained · ' + percent(r.lo) + ' to ' + percent(r.hi),
          r.core + ' stable filters · ' + r.union + ' distinct filters across draws'],
      })) }]} />
  </ChartFrame>
}
