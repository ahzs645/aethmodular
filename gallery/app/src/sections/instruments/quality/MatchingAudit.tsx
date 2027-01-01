import { useMemo } from 'react'
import type { FilterRow } from '@/lib/types'
import { DataTable } from '@/components/DataTable'
import type { Day } from './data'
import { matchPairs } from './dateMatches'
import { BarRows } from '@/components/BarRows'
import { ChartFrame, Segmented } from '@/components/ChartFrame'
import { ComparisonMatrix } from '@/components/ComparisonMatrix'
import { fmt } from '@/lib/format'
import { INK } from '@/lib/theme'
import { useSearchParam } from '@/lib/url'

// Frozen tables from docs/notes/matched-sample-audit-2026-09-10.md. Portal coverage and date
// candidates are different subsets. Null means the audit had no portal export for that site.
const sites = [
  { name: 'Addis', counts: [190, 181, 187, 7] },
  { name: 'JPL', counts: [130, 68, 130, 16] },
  { name: 'Beijing', counts: [163, 73, null, null] },
  { name: 'Delhi', counts: [63, 25, null, null] },
]
const columns = ['Filter pairs', 'IR candidates', 'HIPS windows', 'Time flags']
const examples = [
  { name: 'ETAD-0163', sampled: 22.8, elapsed: 24 },
  { name: 'ETAD-0178', sampled: 24, elapsed: 0 },
  { name: '5 Addis filters', sampled: 24, elapsed: 192, high: 216 },
  { name: '15 JPL filters', sampled: 48, elapsed: 237, high: 238 },
  { name: 'USPA-0243', sampled: 24, elapsed: 23 },
]
function CandidateDates({ rows, all }: { rows: FilterRow[]; all: Record<string, Day[]> }) {
  const pairs = useMemo(() => matchPairs(rows, all), [rows, all])
  const names = Array.from(new Set(pairs.map(p => p.site)))
  const statuses = ['Same day', 'Nearby only', 'No match', 'Unknown']
  const [status, setStatus] = useSearchParam<string>('audit.status', 'All', ['All', ...statuses])
  const count = pairs.filter(p => p.matches?.length).length
  const counts = names.map(site => statuses.map(key => pairs.filter(p => p.site === site && p.status === key).length))
  const shown = pairs.filter(p => status === 'All' || status === p.status)
  return <>
    <p className="experiment-note"><strong>{count} candidate filters out of {pairs.length} HIPS/FTIR pairs</strong> in view. Verified overlap is unknown. Nearby only means an IR reading one day before or after.</p>
    {!!pairs.length && <ComparisonMatrix name="current-candidates" rows={names} columns={statuses} rowLabel="Site" columnLabel="IR date matches"
      max={Math.max(...counts.flat(), 1)} format={v => fmt(v, 0)} legend="Filters" cell={(i, j) => ({ value: counts[i][j],
        tip: [names[i], statuses[j], counts[i][j] + ' filters'] })} />}
    <details className="experiment-records">
      <summary>Inspect filter dates and IR candidates</summary>
      <select aria-label="Filter by date match" value={status} onChange={e => setStatus(e.target.value)}>
        {['All', ...statuses].map(key => <option key={key}>{key}</option>)}
      </select>
      <div style={{ maxHeight: 350, overflow: 'auto' }}>
        {shown.length ? <DataTable rows={shown} rowKey={p => p.id} columns={[
          { key: 'filter', label: 'Filter', value: p => p.id },
          { key: 'date', label: 'Sample date', value: p => p.date || 'Unknown' },
          { key: 'match', label: 'Match', value: p => p.status },
          { key: 'ir', label: 'IR dates', value: p => p.matches?.map(m => m.day).join(', ') || '—' },
        ]} /> : <p>No filters in this group.</p>}
      </div>
    </details>
  </>
}

export function MatchingAudit({ rows, all }: { rows: FilterRow[]; all: Record<string, Day[]> }) {
  const [view, setView] = useSearchParam<string>('audit.matching', 'Hours', ['Hours', 'Candidates', 'Sep audit'])
  return <ChartFrame id="sampling-audit" title={view === 'Hours' ? 'Was the sampler running for the whole window?' : 'Which filters have nearby IR readings?'}
    source="MatchingAudit.tsx" provenance={view === 'Candidates' ? 'Current filters · local daily IR bins including Jacros for Addis · ±1 calendar day' : 'Sep 10, 2026 · matched-sample-audit-2026-09-10.md · historical counts before registry exclusions'}
    subtitle="The Candidates view uses the current filters with finite HIPS Fabs and FTIR EC. Each filter counts once. Same day takes precedence over a neighbor. Unknown means a missing site series or sample date. No match means no finite IR reading in the three daily bins. Addis uses the longer Jacros series. The historical tabs use the September report. The ±1-day search found candidate dates for HIPS and infrared black carbon. HIPS windows count positive collection intervals linked to HIPS filters. Time flags count timing problems across all portal records. These columns describe different populations. Dashes mean missing portal data. The duration examples show all 23 flagged records. For ranges the bars use the shortest elapsed window."
    controls={<Segmented label="Audit" value={view} onChange={setView} options={['Hours', 'Candidates', 'Sep audit']} />}>
    {view === 'Candidates' ? <CandidateDates rows={rows} all={all} /> : <>
    <p className="experiment-note">Sep 10 audit · {view === 'Hours' ? 'Sampled / elapsed hours. The active periods within each window are unknown.' : '347 candidate dates across 546 filter pairs. Verified overlap is unknown. Columns count different subsets.'}</p>
    {view === 'Hours' ? <>
      <div className="experiment-scroll" tabIndex={0} role="region" aria-label="Reported sampled hours and collection window lengths">
        <div style={{ minWidth: 256 }}>
          <BarRows axis={{ label: 'Hours', ticks: 3, format: v => fmt(v, 0) }} rowHeight={40} rows={examples.map(r => {
            const span = r.elapsed + (r.high ? '–' + r.high : '')
            return { key: r.name, label: r.name.replace(' filters', ''), bars: [
              { key: 'Sampled', value: r.sampled, color: INK.accent },
              { key: 'Elapsed', value: r.elapsed, color: INK.muted },
            ], valueLabel: r.sampled + ' / ' + span, tip: [r.name, r.sampled + ' h sampled', span + ' h elapsed',
              r.elapsed < r.sampled ? 'Inconsistent timing metadata' : 'Active periods unknown'] }
          })} />
        </div>
      </div>
      <p className="experiment-note">Upper bar · sampled. Lower bar · elapsed, shortest in each range. The five Addis filters are ETAD-0241–0245. ETAD-0178 has identical start and end times. USPA-0243 reports more hours than elapsed.</p>
    </> : <ComparisonMatrix name="sampling-audit" rows={sites.map(r => r.name)} columns={columns} rowLabel="Site" columnLabel="September audit"
      max={200} format={v => fmt(v, 0)} legend="Records" cell={(i, j) => ({ value: sites[i].counts[j], label: String(sites[i].counts[j] ?? '—'),
        tip: [sites[i].name, columns[j], String(sites[i].counts[j] ?? 'No portal export')] })} />}
    </>}
  </ChartFrame>
}
