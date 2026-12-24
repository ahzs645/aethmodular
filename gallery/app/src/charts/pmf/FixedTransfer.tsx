import { useMemo } from 'react'
import { ChartGuide } from '@/components/ChartGuide'
import { ChartFrame, Empty, Segmented, Select } from '@/components/ChartFrame'
import { BarRows } from '@/components/BarRows'
import { Key } from '@/components/Key'
import { Panels } from '@/components/Panels'
import { Readouts } from '@/components/Readouts'
import { SweepPlot } from '@/components/SweepPlot'
import { useFitHeight } from '@/lib/chartFit'
import { downloadCsv } from '@/lib/export'
import { auditFits, patterns, within } from '@/lib/fixedPmf'
import { useFixedPmf, useProjectedRows } from '@/lib/fixedPmfSession'
import { baseFilterId, useHighlightActions } from '@/lib/highlight'
import { useSearchParam } from '@/lib/url'
import { siteCodeColor } from '@/lib/siteColours'
import { pct } from '@/lib/format'
import { INK } from '@/lib/theme'
import type { FilterRow, MetaFile } from '@/lib/types'

type Props = { rows: FilterRow[]; meta: MetaFile; onAll?: () => void; onInspect?: () => void }
const cohorts = ['Outside reference', 'All eligible', 'Outside Addis'] as const

export function FixedTransfer({ rows, meta, onAll, onInspect }: Props) {
  const { run, limit, mode, setRule, setCustom, weight, setWeight, modes } = useFixedPmf()
  const eligible = useProjectedRows(rows)
  const height = useFitHeight()
  const { pinnedId, setPinned } = useHighlightActions()
  const [cohort, setCohort] = useSearchParam<typeof cohorts[number]>('fixed.transfer', cohorts[0], cohorts)
  const groups = useMemo(() => {
    const bySite = new Map<string, typeof eligible>()
    for (const item of eligible) {
      if (cohort === 'Outside reference' && item.sample.ref) continue
      if (cohort === 'Outside Addis' && item.row.code === 'ETAD') continue
      const code = item.row.code
      if (!bySite.has(code)) bySite.set(code, [])
      bySite.get(code)!.push(item)
    }
    return [...bySite].map(([code, items]) => ({ code, label: items[0].row.site, items, scans: items.map(s => s.sample) }))
      .sort((a, b) => a.label.localeCompare(b.label))
  }, [eligible, cohort])
  const [curve, setSelected] = useSearchParam<string>('fixed.curve', '*')
  const target = groups.find(g => g.code === curve)
  const selected = target?.code ?? '*'
  const scans = useMemo(() => target?.scans ?? groups.flatMap(g => g.scans), [groups, target])
  const audit = useMemo(() => auditFits(scans, mode, limit), [scans, mode, limit])
  const bars = useMemo(() => groups.map(g => {
    const current = auditFits(g.scans, mode, limit)
    const other = auditFits(g.scans, 1 - mode, limit)
    return { key: g.code, label: g.label, color: siteCodeColor(meta, g.code), value: current.rate,
      marks: [{ value: other.rate!, color: INK.fit }], valueLabel: pct(current.rate, 1),
      tip: [g.label + ' · ' + g.code, current.count + ' of ' + current.n + ' within limit',
        pct(other.rate, 1) + ' with the other weighting', current.changed.length + ' flags change', 'Select to isolate the curve'] }
  }).sort((a, b) => b.value! - a.value!), [groups, mode, limit, meta.sites])
  const names = ['Reference', run?.alternative ?? 'Alternative']
  const alt = names[1]
  const max = Math.max(25, Math.ceil(limit * 10) * 10)
  const series = useMemo(() => ['Reference', alt].map((label, i) => ({
    id: label, label, color: i ? INK.warn : INK.accent, width: i === mode ? 2.4 : 1.5, dash: i ? '5 3' : undefined,
    points: Array.from({ length: 51 }, (_, j) => {
      const x = j * max / 50
      const n = scans.reduce((n, s) => n + Number(within(s.fits[i], x / 100)), 0)
      return { x, y: scans.length ? n / scans.length : null,
        tip: [label + ' · ' + pct(x / 100, 1) + ' limit', n + ' of ' + scans.length + ' within limit', 'Use this limit'] }
    }),
  })), [scans, alt, mode, max])
  const nextChange = () => {
    const i = audit.changed.findIndex(s => baseFilterId(s.id) === baseFilterId(pinnedId ?? ''))
    const next = audit.changed[(i + 1) % audit.changed.length]
    if (next) { setPinned(baseFilterId(next.id)); onInspect?.() }
  }
  const exportSummary = () => {
    if (!run) return
    downloadCsv(['site', 'cohort', 'model_sha256', 'active_weighting', 'residual_limit', 'filters',
      'within_reference_weights', 'within_alternative_weights', 'flags_changed', 'undefined_residual'],
    groups.map(g => {
      const a = auditFits(g.scans, 0, limit), b = auditFits(g.scans, 1, limit)
      return [g.code, cohort, run.version, names[mode], limit, a.n, a.count, b.count, a.changed.length, a.undefinedCount]
    }), 'PMF site comparison')
  }
  const exportFits = () => {
    if (!run) return
    downloadCsv(['scan_id', 'scan_date', 'model_sha256', 'weighting', 'residual_limit', 'residual', 'within_limit',
      'organic_matter_ug_m3', ...patterns.map(p => p + ' ug/m3'), ...patterns.map(p => p + ' fraction')],
    scans.map(s => {
      const f = s.fits[mode]
      return [s.id, s.date, run.version, names[mode], limit, f.residual,
        f.residual === null ? null : Number(within(f, limit)), f.total, ...f.mass, ...f.mass.map(v => f.total ? v / f.total : null)]
    }), 'Private PMF contributions')
  }
  const count = audit.n
  const source = target?.label ?? 'Selected sites'
  return <ChartFrame id="fixedtransfer" title="How well do the profiles transfer?"
    subtitle="Compare the two fits at a common residual limit. Outside the reference excludes the filters used to recover the shapes, including when you select Addis."
    controls={<>
      {onAll && <button className="btn" onClick={() => { setSelected('*'); onAll() }}>All sites in file</button>}
      <Segmented label="Cohort" value={cohort} options={cohorts} onChange={v => { setCohort(v); setSelected('*') }} />
      <Select label="Curve" options={['*', ...groups.map(g => g.code)]} value={selected} onChange={setSelected}
        optionLabel={code => groups.find(g => g.code === code)?.label ?? 'Selected sites'} />
      <Segmented label="Blank weights" options={modes} value={weight} onChange={setWeight} optionLabel={v => v === 'Reference' ? v : alt} />
      <button className="btn" onClick={() => setRule('Reference')}>Reference limit</button>
      <button className="btn" disabled={!audit.changed.length} onClick={nextChange}>Next changed filter</button>
    </>}>
    {!run ? <Empty>Open a private bundle in Fixed PMF profiles.</Empty> : !count ?
      <Empty>No filters match. Choose All eligible or widen the Samples selection.</Empty> : <>
      <Readouts items={[
        { label: 'Within limit', value: pct(audit.rate, 1), sub: audit.count + ' of ' + count + ' · ' + source },
        { label: 'Residual limit', value: pct(limit, 2), sub: 'Same cutoff on both fits' },
        { label: 'Flags that change', value: audit.changed.length, sub: 'On switching weights' },
        { label: 'Only ' + names[mode], value: audit.gained, sub: 'Within the limit' },
        { label: 'Only ' + names[1 - mode], value: audit.lost, sub: 'Within the limit' },
      ]} />
      <Panels letters={false} panels={[
        { key: 'sites', title: 'Within limit by site', note: groups.length + ' sites', min: 290, basis: 430, render: p =>
          <div style={{ maxHeight: p.expanded ? undefined : Math.max(182, Math.floor(((height ?? 500) - 135) / 26) * 26), overflowY: 'auto' }}>
            <BarRows rows={bars} rowHeight={26} barHeight={13} format={v => pct(v)} domain={[0, 1]}
              axis={{ ticks: 4 }} selected={selected} onRow={b => setSelected(b.key === selected ? '*' : b.key)} />
          </div> },
        { key: 'threshold', title: 'Sensitivity to the residual limit', note: source, min: 315, basis: 610, render: p => <>
          <SweepPlot width={p.width} height={Math.max(185, Math.min(330, (p.height ?? 400) - 70))} series={series}
            xDomain={[0, max]} xLabel="Residual limit (%)" yDomain={[0, 1]} yLabel="Within limit" yFormat={v => pct(v)}
            xMarkers={[{ at: 100 * limit, color: INK.fit }]}
            onPoint={(_, point) => { setCustom(String(point.x)); setRule('Custom') }} />
          <Key items={series.map(s => ({ label: s.label, color: s.color, kind: s.dash ? 'dash' : 'line' }))} />
        </> },
      ]} />
      {!!audit.undefinedCount && <p className="chart-note">{audit.undefinedCount} undefined residuals remain in the denominator and require review.</p>}
      <div className="frame-controls">
        <ChartGuide trigger="Reading the comparison" heading="Reading the site comparison">
          <p>Choose a bar to isolate that site. Ticks show the other weighting. Pick a point on either curve to change only the cutoff.</p>
          <p>A close fit indicates spectral resemblance. Local source assignments need independent evidence.</p>
        </ChartGuide>
        <button className="btn" onClick={exportSummary}>Site comparison CSV</button>
        <button className="btn" title="Includes filter IDs and fitted masses. Keep this file private." onClick={exportFits}>Private contributions CSV · {count}</button>
      </div>
    </>}
  </ChartFrame>
}
