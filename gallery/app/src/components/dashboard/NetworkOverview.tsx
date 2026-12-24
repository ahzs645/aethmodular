import { useMemo } from 'react'
import { useAxisFields } from '@/components/AxisFieldPopover'
import { Segmented } from '@/components/Controls'
import { FieldSelect } from '@/components/FieldSelect'
import { useDashboardDetails } from '@/lib/dashboardDetails'
import { useDashboardTV } from '@/lib/chartFit'
import { useHipsView, viewCurve } from '@/lib/plotUse'
import { curveLabel, HIPS_SCOPES } from '@/lib/hipsLinearise'
import { measuredRows } from '@/lib/metricDefinition'
import { comparisonFields, fieldSummary, FTIR_EC } from '@/lib/siteCards'
import { f2, chemText } from '@/lib/format'
import { IQR_MIN_N, mean } from '@/lib/stats'
import { baseUnit, prettyUnit } from '@/lib/theme'
import { HIPS_BC, HIPS_TAU } from '@/lib/viewFields'
import type { FilterRow, MetaFile } from '@/lib/types'
import type { SamplingChoice } from '@/lib/availability'
import { ComparisonPicker, SamplingPicker, useLinkedSites } from './NetworkSampling'
import { NetworkHips } from './NetworkHips'

export const NETWORK_VIEWS = ['Map', 'FTIR vs HIPS'] as const
export type NetworkView = typeof NETWORK_VIEWS[number]

/** The map summarises one value per site. The figures above it describe individual filters. */
export function NetworkOverview({ sampling, rows, meta, field, ecField, view, setView }: {
  sampling: SamplingChoice; rows: FilterRow[]; meta: MetaFile; field: string; ecField: string
  view: NetworkView; setView: (view: NetworkView) => void
}) {
  const details = useDashboardDetails()
  const tv = useDashboardTV()
  const hips = useHipsView(false)
  const filters = useLinkedSites()?.filters
  const axes = useAxisFields()
  const counts = filters?.state.hipsView
  const hipsIds = counts?.inScopeIds
  const measuredBC = filters?.measuredBC
  const { metrics, count, withFilters, dates, change } = useMemo(() => {
    const physical = measuredRows(rows, [])
    const fields = comparisonFields(ecField)
    if (view === 'Map' && !fields.includes(field)) fields.push(field)
    const metrics = fields.map(key => {
      const result = fieldSummary(rows, key, hipsIds)
      return { key, ...result, sites: new Set(result.contributors.map(r => r.code)).size }
    })
    const bc = metrics.find(m => m.key === HIPS_BC)
    const change = measuredBC && bc?.summary && bc.contributors.every(r => measuredBC.has(r.id))
      ? { before: mean(bc.contributors.map(r => measuredBC.get(r.id))), after: bc.summary.mean } : null
    return { metrics, change, count: physical.length, withFilters: new Set(physical.map(r => r.code)).size,
      dates: physical.map(r => r.date).filter(Boolean).sort() }
  }, [rows, field, ecField, hipsIds, view, measuredBC])
  const mapField = (key: string) => {
    if (view !== 'Map') setView('Map')
    axes?.set('field', key)
  }
  const matched = filters && filters.compare !== 'Available'
  if (tv) {
    const curve = viewCurve(hips)
    const rule = hips.scope === 'past' ? `τ ≥ ${f2(hips.cut)}` : HIPS_SCOPES.find(s => s.key === hips.scope)?.label
    return <div className="tv-overview">
      <div className="tv-network-heading">
        <div><strong>SPARTAN</strong><span>{sampling.value} sites{matched && ` · ${filters.compare}`}</span></div>
        <span>{dates.length ? `${dates[0]} → ${dates[dates.length - 1]}` : 'No filters in this view'}</span>
      </div>
      <div className="tv-coverage"><b>{withFilters}</b> sites with filters · <b>{count.toLocaleString()}</b> filters</div>
      <div className="tv-metrics">
        {metrics.map(({ key, summary, contributors, sites }) => {
          const unit = prettyUnit(baseUnit(meta.field_units[key]))
          return <section key={key} data-field={key}>
            <strong>{key === FTIR_EC ? 'FTIR EC' : chemText(key)}</strong>
            <div className="tv-median"><b>{f2(summary?.median)}</b><span>median{unit && ` · ${unit}`}</span></div>
            <div>Mean <b>{f2(summary?.mean)}</b></div>
            <div>Middle 50% <b>{summary && summary.n >= IQR_MIN_N ? `${f2(summary.q25)}–${f2(summary.q75)}` : '—'}</b></div>
            <div className="tv-contributors">{contributors.length.toLocaleString()} filters · {sites} sites</div>
          </section>
        })}
      </div>
      {counts && curve && <div className="tv-hips">
        <span>HIPS linearised · {rule} · {curveLabel(curve)}</span>
        {change && <span>Mean BC <b>{f2(change.before)} → {f2(change.after)}</b> {prettyUnit(baseUnit(meta.field_units[HIPS_BC]))}</span>}
      </div>}
    </div>
  }
  return <div className="network-overview">
    <div className="network-title">
      <strong>SPARTAN</strong>
      <SamplingPicker sampling={sampling} />
      {filters && <ComparisonPicker filters={filters} />}
    </div>
    <div className="network-coverage">
      <span><b>{withFilters} / {sampling.groups[sampling.value].size}</b> sites with filters · <b>{count.toLocaleString()}</b> {matched && 'matched '}filters</span>
      <span>{dates.length ? `${dates[0]} → ${dates[dates.length - 1]}` : 'No filters in this view'}</span>
      <span>Recent since {sampling.cutoff} · {sampling.groups.Undated.size} undated</span>
    </div>
    <table className="network-totals" aria-label="Statistics by measurement">
      <thead><tr><th scope="col">Measurement</th><th scope="col">Contributors</th>
        <th scope="col">Median</th><th scope="col">Mean</th><th scope="col">Middle 50%</th></tr></thead>
      <tbody>{metrics.map(({ key, summary, contributors, sites, linearised }) => {
        const label = key === FTIR_EC ? 'FTIR EC' : chemText(key)
        const unit = prettyUnit(baseUnit(meta.field_units[key]))
        const selected = view === 'Map' && key === field
        const note = `Each physical filter with a finite ${label} value counts once. Sites with more measured filters contribute more observations.`
        return <tr key={key} className={selected ? 'is-mapped' : undefined} data-field={key}>
          <th scope="row"><button type="button" className="network-field" aria-pressed={selected}
            aria-label={`Map ${label}`} title={`Show ${label} on the map`} disabled={!axes}
            onClick={() => mapField(key === ecField ? FTIR_EC : key)}>
            {label} {unit && <small>({unit})</small>}
          </button></th>
          <td><button type="button" className="pill-link" disabled={!summary || !details} title={note}
            aria-label={`Show contributing filters for ${label}`}
            onClick={() => details?.({ title: `${label} · network statistics`, rows: contributors,
              fields: [...new Set([key, ...comparisonFields(ecField), HIPS_TAU])], note })}>
            {contributors.length.toLocaleString()} filters · {sites} sites
            {linearised != null && <span> · {linearised.toLocaleString()} linearised</span>}
          </button></td>
          <td>{f2(summary?.median)}</td><td>{f2(summary?.mean)}</td>
          <td>{summary && summary.n >= IQR_MIN_N ? `${f2(summary.q25)}–${f2(summary.q75)}` : '—'}</td>
        </tr>
      })}</tbody>
    </table>
    {filters && <NetworkHips filters={filters} />}
    {counts && <div className="network-hips-status" role="status">
      <span className="network-hips-count" title="Dashboard filters with lab or public HIPS, before extra tile filters. Missing volume or an undefined correction leaves HIPS unavailable.">
        Lab or public HIPS · {counts.linearised.toLocaleString()} linearised · {counts.asMeasured.toLocaleString()} measured
        {counts.dropped > 0 && ` · ${counts.dropped.toLocaleString()} unavailable`}
      </span>
      {change && <span className="network-change" title="Measured and current means on exactly the filters in the HIPS BC row, using the same MAC">
        Mean HIPS BC · {f2(change.before)} → <strong>{f2(change.after)}</strong> {prettyUnit(baseUnit(meta.field_units[HIPS_BC]))}
      </span>}
    </div>}
    <div className="network-view">
      <Segmented value={view} options={NETWORK_VIEWS} onChange={setView} optionLabel={v => v} />
      {view === 'Map' && axes && <FieldSelect label="" value={axes.value.field} meta={meta} title="Map measurement" onChange={mapField} />}
    </div>
  </div>
}
