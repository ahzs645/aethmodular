import { ChartGuide } from '@/components/ChartGuide'
import { useMemo } from 'react'
import { BarRows } from '@/components/BarRows'
import { ChartFrame, Empty, Segmented, Select } from '@/components/ChartFrame'
import { Crossplot, type CrossPoint } from '@/components/Crossplot'
import { FacetGrid } from '@/components/FacetGrid'
import { useGalleryData } from '@/hooks/useGalleryData'
import { useMac } from '@/lib/mac'
import { useCountedFilter } from '@/lib/markedRows'
import { BIOMASS_SOURCES, dominantShare } from '@/lib/pmfCoverage'
import { PAPER_COLORS } from '@/lib/pmfPaper'
import { DataTable } from '@/components/DataTable'
import { Key } from '@/components/Key'
import { ScatterPlot, type ScatterPoint } from '@/components/ScatterPlot'
import { Readouts } from '@/components/Readouts'
import { addisProjections, compareMass, methods, readReplay, totalMass } from '@/lib/addisReplay'
import { useFitHeight } from '@/lib/chartFit'
import { downloadCsv } from '@/lib/export'
import { patterns } from '@/lib/fixedPmf'
import { useFixedPmf } from '@/lib/fixedPmfSession'
import { fmt, pct } from '@/lib/format'
import { useHighlightActions } from '@/lib/highlight'
import { INK } from '@/lib/theme'
import { useSearchParam } from '@/lib/url'
import { FilePick } from './FixedProfiles'

const groups = ['All Addis', 'Additional', 'Archive matches', 'Changed dominant'] as const
const displays = ['OM share', 'Mean µg/m³'] as const
const summary = (rows: number[][], share: boolean) => {
  const sums = patterns.map((_, k) => totalMass(rows.map(row => row[k])))
  const scale = share ? totalMass(sums) : rows.length
  return sums.map(v => v / scale)
}

type AddisRow = ReturnType<typeof addisProjections>[number]
const fields = ['Total modeled OM', ...patterns, 'Spectral error']
function Timeline({ rows, method }: { rows: AddisRow[]; method: string }) {
  const [field, setField] = useSearchParam<string>('replay.field', fields[0], fields)
  const { setPinned } = useHighlightActions()
  const error = field === 'Spectral error'
  const points = useMemo(() => {
    const marks: ScatterPoint[] = []
    const index = patterns.indexOf(field)
    const mass = (v: number[]) => index < 0 ? totalMass(v) : v[index]
    for (const row of rows) {
      const push = (label: string, color: string, value: number, hollow = false) =>
        marks.push({ key: label + row.id, id: row.id, x: +new Date(row.date + 'T12:00:00'), y: value,
          color, r: hollow ? 4 : 2.8, hollow, tip: [row.id + ' · ' + row.date, label, field + ' · ' + (error ? pct(value, 2) : fmt(value, 3) + ' µg/m³')] })
      push('Recovered', INK.accent, error ? row.residual : mass(row.reference))
      push(method + ' fixed', INK.warn, error ? row.replayError : mass(row.projected), true)
      if (!error && row.archived) push('Published PMF', INK.fit, mass(row.archived))
    }
    return marks
  }, [rows, field, method, error])
  return <>
    <div className="frame-controls">
      <Select label="By sampling date" options={fields} value={field} onChange={setField} />
      <span className="frame-readout">Select a point to inspect that filter below.</span>
    </div>
    <ScatterPlot points={points} xScale="time" xLabel="Sampling date" yLabel={field + (error ? ' (%)' : ' (µg/m³)')}
      xTicks={5} yInclude={[0]} yFormat={error ? v => fmt(v * 100, 1) : undefined} fit="none" height={230}
      note={false} onPick={p => { if (p.id) setPinned(p.id) }} />
    <Key items={[{ label: 'Recovered', color: INK.accent }, { label: method + ' fixed', color: INK.warn, kind: 'hollow' },
      ...!error && rows.some(r => r.archived) ? [{ label: 'Published PMF', color: INK.fit }] : []]} />
  </>
}

const views = ['Walkthrough', 'Crossplots'] as const
const pairLabels = ['Published vs recreated', 'Published vs recovered', 'Published vs fixed', 'Recovered vs fixed', 'HIPS BC vs FTIR EC']
const pairs = ['Archive vs joint', 'Archive vs recovered', 'Archive vs fixed', 'Recovered vs fixed', 'HIPS BC vs FTIR EC'] as const
type Pair = typeof pairs[number]
const combined = 'Charcoal + wood'
const allOM = 'Total modeled OM'
const panels = ['Charcoal', 'Wood Burning', combined, 'Fossil Fuel Combustion', 'Polluted Marine', 'Sea Salt Mixed']
const sets = ['Six panels', 'Wood and charcoal', allOM] as const
const grouping = ['Archive', 'Recovered', 'Selected fit'] as const

function Crossplots({ rows, method, pair, setPair, group, setGroup, source, setSource }: {
  rows: AddisRow[]; method: string; pair: Pair; setPair: (v: Pair) => void
  group: typeof groups[number]; setGroup: (v: typeof groups[number]) => void
  source: typeof grouping[number]; setSource: (v: typeof grouping[number]) => void
}) {
  const { data } = useGalleryData()
  const mac = useMac()
  const counts = useCountedFilter()
  const [set, setSet] = useSearchParam<typeof sets[number]>('replay.panels', sets[0], sets)
  const optical = pair === pairs[4], bothFixed = pair === pairs[3]
  const xName = optical ? 'HIPS BC' : bothFixed ? 'Recovered' : 'Published PMF'
  const yName = optical ? 'FTIR EC' : pair === pairs[0] ? 'Recreated PMF' : pair === pairs[1] ? 'Recovered' : method + ' fixed'
  const plots = useMemo(() => {
    const filters = new Map(data?.filters.rows.map(r => [r.id, r]))
    const labels = optical ? ['All matched', ...panels.filter(s => s !== combined)] :
      set === sets[0] ? panels : set === sets[1] ? panels.slice(0, 3) : [allOM]
    return labels.map(label => {
      const points: CrossPoint[] = []
      const value = (a: number[]) => label === allOM ? totalMass(a) : label === combined ?
        totalMass(BIOMASS_SOURCES.map(s => a[patterns.indexOf(s)])) : a[patterns.indexOf(label)]
      for (const row of rows) {
        const rec = filters.get(row.id)
        let x: number, y: number
        if (optical) {
          const masses = source === grouping[0] ? row.archived : source === grouping[1] ? row.reference : row.projected
          if (!masses || !rec) continue
          const dom = dominantShare(Object.fromEntries(patterns.map((s, i) => [s, masses[i]])), patterns)
          if (!dom || (label !== 'All matched' && dom.source !== label)) continue
          const fabs = rec['HIPS Fabs'], ec = rec['EC (FTIR)']
          const bc = mac.fromFabs(typeof fabs === 'number' ? fabs : null)
          if (bc == null || typeof ec !== 'number') continue
          x = bc
          y = ec
        } else {
          const a = bothFixed ? row.reference : row.archived
          const b = pair === pairs[0] ? row.joint : pair === pairs[1] ? row.reference : row.projected
          if (!a || !b) continue
          x = value(a)
          y = value(b)
        }
        points.push({ id: row.id, x, y, color: PAPER_COLORS[label] ?? INK.accent,
          tip: [row.id + ' · ' + row.date, label, xName + ' · ' + fmt(x, 3) + ' µg/m³', yName + ' · ' + fmt(y, 3) + ' µg/m³',
            yName + ' minus ' + xName + ' · ' + fmt(y - x, 3) + ' µg/m³'] })
      }
      return { label, points }
    })
  }, [data, rows, set, optical, pair, source, bothFixed, mac, xName, yName])
  const n = plots[0].points.filter(p => counts(p.id)).length
  return <>
    <h3>Filter-by-filter crossplots</h3>
    <div className="frame-controls">
      <Select label="Comparison" options={[...pairs]} optionLabel={v => pairLabels[pairs.indexOf(v as Pair)]} value={pair} onChange={v => setPair(v as Pair)} />
      {optical ? <Segmented label="Dominant factor from" options={grouping} optionLabel={v => v === grouping[0] ? 'Published' : v} value={source} onChange={setSource} />
        : <Segmented label="Panels" options={sets} value={set} onChange={setSet} />}
      {(bothFixed || (optical && source !== grouping[0])) &&
        <Segmented label="Filters" options={groups} value={group} onChange={setGroup} />}
      <span className="frame-readout">{n} paired filters</span>
      <ChartGuide trigger="Reading the crossplots" heading="Reading the crossplots">
        <p>{n} paired filters after gallery exclusions. {optical
      ? <>The five groups use the largest modeled organic matter contribution. HIPS BC uses Fabs divided by MAC {fmt(mac.mac, 2)}. Deming λ = {fmt(mac.lambda, 2)}. This optical comparison cannot establish EC accuracy or source identity.</>
      : <>{bothFixed ? 'Both fixed libraries see the same spectra. Agreement can reflect shared inputs.' :
        'Each point compares the same archived filter. The archive informed the fit.'} The dashed diagonal marks equality. Deming uses λ = 1 as an equal-error assumption. A high R² can still hide a bias.</>}
      {' '}Select a point to pin the filter across panels. The fit follows Plot settings. {pair === pairs[0] && 'Projection weights only affect the fixed estimates below.'}</p>
        <p>R² is squared Pearson correlation. MAE is mean absolute error in µg/m³. Compare the fit with the diagonal to check whether one estimate tends to run higher.</p>
      </ChartGuide>
    </div>
    {n ? <FacetGrid items={plots} minCell={304} maxCols={3} maxCell={plots.length === 1 ? 540 : 398}
      itemKey={p => p.label} label={p => p.label} share mode={optical ? 'Shared' : 'Own'}
      render={(p, width) => <Crossplot title={p.label} points={p.points} maxSide={width - 72} grouping="pooled"
        xLabel={xName + ' (µg/m³)'} yLabel={yName + ' (µg/m³)'} errorRatio={optical ? mac.lambda : 1} />} />
      : <Empty>No paired observations in this selection.</Empty>}
  </>
}

export function AddisReplay() {
  const height = useFitHeight()
  const { run, loading, error, mode, modes, setWeight, weight } = useFixedPmf()
  const { pinnedId, setPinned } = useHighlightActions()
  const [view, setView] = useSearchParam<typeof views[number]>('replay.view', views[0], views)
  const [pair, setPair] = useSearchParam<Pair>('replay.pair', pairs[0], pairs)
  const [source, setSource] = useSearchParam<typeof grouping[number]>('replay.source', grouping[0], grouping)
  const focused = view === views[1]
  const [method, setMethod] = useSearchParam<typeof methods[number]>('replay.fit', methods[0], methods)
  const [group, setGroup] = useSearchParam<typeof groups[number]>('replay.group', groups[0], groups)
  const [display, setDisplay] = useSearchParam<typeof displays[number]>('replay.units', displays[0], displays)
  const data = useMemo(() => {
    if (!run?.replay) return null
    try {
      const replay = readReplay(run)
      const winner = replay.fits[methods.indexOf(method)]
      const rows = addisProjections(run, replay, winner, mode)
      return { replay, winner, rows, matched: rows.filter(r => r.archived),
        additional: rows.filter(r => !r.archived), changed: rows.filter(r => r.changed), error: '' }
    } catch { return { error: 'The replay and Addis scans could not be matched.' } }
  }, [run, method, mode])
  const title = 'Published PMF vs Recreated PMF'
  if (!run || !data?.rows) return <ChartFrame id="addisreplay" title={title} controls={<FilePick />}>
    <Empty>{error || data?.error || (loading ? 'Loading the private study…' : 'Open the private PMF bundle with the saved Addis search replay.')}</Empty>
  </ChartFrame>
  const { winner, rows, replay } = data
  const inventory = replay.inventory
  const matched = data.matched
  const original = matched.map(r => r.archived!), joint = matched.map(r => r.joint!), fixed = matched.map(r => r.reference)
  const search = compareMass(original, joint), recovery = compareMass(original, fixed)
  const archiveOnly = pair !== pairs[3] && (pair !== pairs[4] || source === grouping[0])
  const subset = focused && archiveOnly ? matched : [rows, data.additional, matched, data.changed][groups.indexOf(group)]
  const sample = subset.find(r => r.id === pinnedId) ?? subset.find(r => r.archived) ?? subset[0]
  const share = display === displays[0]
  const format = (v: number) => share ? pct(v, 1) : fmt(v, 3)
  const plot = (series: { label: string; color: string; values: number[][] }[]) => {
    const values = series.map(s => summary(s.values, share))
    const bars = patterns.map((name, j) => ({
      key: name, label: name, bars: series.map((s, k) => ({ key: s.label, color: s.color, value: values[k][j] })),
      valueLabel: values.map(v => format(v[j])).join(' / '),
      tip: [name, ...series.map((s, k) => s.label + ' · ' + format(values[k][j]))],
    }))
    return <>
      <BarRows rows={bars} format={format} rowHeight={height ? 36 : 42} barHeight={height ? 25 : 31}
        axis={{ ticks: 5, label: share ? 'Share of total modeled organic matter' : 'Mean organic matter (µg/m³)' }} />
      <Key items={series.map(s => ({ label: s.label, color: s.color, kind: 'bar' }))} />
    </>
  }
  const limit = run.weights[0].limit
  const count = (key: 'residual' | 'replayError') => subset.filter(s => s[key] <= limit + 1e-12).length
  const exportRows = () => downloadCsv(['filter','sample_date','method','set','scoring_weights','reference_error','replay_error',
    ...['archive','joint','recovered','replay_fixed'].flatMap(s => patterns.map(name => s + '_' + name + '_ugm3'))],
  subset.map(r => [r.id, r.date, method, winner.index, weight, r.residual, r.replayError,
    ...[r.archived, r.joint, r.reference, r.projected].flatMap(a => a ?? patterns.map(() => null))]), 'Addis-private-replay')
  return <ChartFrame id="addisreplay" title={title}
    subtitle="How closely can we reproduce the five archived organic matter contributions, and what happens when we apply those profiles to more filters?"
    controls={<>
      <Segmented label="Presentation" options={views} value={view} onChange={setView} />
      <Segmented label="Search result" value={method} options={methods} onChange={setMethod} />
      {focused && <Segmented label="Projection weights" value={weight} options={modes} onChange={setWeight}
        optionLabel={v => v === 'Alternative' ? run.alternative : v} />}
      {!focused && <Segmented label="Display" value={display} options={displays} onChange={setDisplay} />}
      <FilePick />
    </>}>
    <div className="frame-controls">
      <strong>{method} · blank set {winner.index.toLocaleString('en-US')}</strong>
      <ChartGuide trigger={'What is the ' + method + ' joint fit?'} heading={method + ' joint fit'}>
        <p><strong>Joint</strong> means the model estimates five shared spectral profiles and their amplitudes on each filter together. A fixed fit keeps the profiles and estimates only the amplitudes.</p>
        <p><strong>Wide Huber</strong> gives a large mismatch less influence once its magnitude exceeds four standard deviations of the 12 field blanks at that wavenumber. Below the cutoff the penalty is quadratic. Above it the penalty grows linearly. The measurement stays in the fit.</p>
        <p><strong>Narrow Huber</strong> uses four standard errors of the blank mean. With 12 blanks, the wide cutoff is about 3.46 times as large. <strong>Standard</strong> uses a quadratic penalty throughout.</p>
        <p>We matched the factors by spectral similarity and calibrated amplitudes using published total organic matter and sampled volumes. The published results informed the selection. The original blank list remains unknown.</p>
        <p><strong>Selected {method} fit</strong> · Seed {winner.seed} · Rotation step {winner.push} · {winner.steps} initial sweeps · Minimum matched profile cosine {fmt(winner.cosine, 3)}.</p>
        <p>ETAD field blanks · {winner.blanks.map(b => b.slice(5, 9)).join(' · ')}</p>
      </ChartGuide>
    </div>
    {!focused && <>
    <h3>1. Reconstruct the 2023 solution</h3>
    <div className="frame-controls">
      <span className="frame-readout">Naveed’s published PMF · 101 of 102 filters matched · 50,388 blank sets tested</span>
      <ChartGuide trigger="How we recreated it" heading="Recreating the published PMF">
        <p>One archived scan was flat. For the remaining 101 filters, the recovered library uses Naveed’s spectral amplitudes and the measured spectra to solve for five nonnegative shapes. Published contributions and sample volumes set the conversion to µg/m³.</p>
        <p>For the recreated PMF we estimated profiles and amplitudes together on the A100. We tried every choice of 12 of 19 blanks under three losses on 398 channels, using seeds 1, 10 and 100 and an unrotated fit plus five rotation settings.</p>
        <p>We rechecked the 4,382 combinations below 15% misfit on all 1,591 channels. Across methods, 3,071 distinct sets passed. Rust reproduced the three selected fits to saved precision.</p>
        <p>Misfit divides the norm of all 505 contribution differences by the published norm. Both reconstructions use the published results. Neither independently validates source identities.</p>
      </ChartGuide>
    </div>
    <DataTable rows={replay.fits} rowKey={f => f.method} highlight={f => f === winner} columns={[
      { key: 'method', label: 'Loss', value: f => methods[replay.fits.indexOf(f)] },
      { key: 'set', label: 'Blank set', value: f => f.index.toLocaleString('en-US'), num: true },
      { key: 'checked', label: 'Rechecked', value: f => f.candidates, num: true },
      { key: 'passed', label: 'Below 15%', value: f => f.confirmed, num: true },
      { key: 'seed', label: 'Seed', value: f => f.seed, num: true },
      { key: 'rotation', label: 'Rotation step', value: f => f.push, num: true },
      { key: 'misfit', label: 'Best misfit', value: f => pct(f.misfit, 3), num: true },
    ]} />
    <h3>2. Compare the same 101 filters</h3>
    <Readouts items={[
      { label: 'Recreated · relative misfit', value: pct(search.misfit, 2), sub: 'Across all 505 contributions' },
      { label: 'Recreated · same dominant factor', value: search.same + ' / 101' },
      { label: 'Recovered · relative misfit', value: pct(recovery.misfit, 2), sub: weight + ' scoring weights' },
      { label: 'Recovered · same dominant factor', value: recovery.same + ' / 101' },
    ]} />
    {plot([{ label: 'Published PMF', color: INK.fit, values: original },
      { label: 'Recreated PMF · ' + method, color: INK.warn, values: joint },
      { label: 'Recovered profiles', color: INK.accent, values: fixed }])}
    <DataTable rows={patterns} rowKey={s => s} columns={[
      { key: 'name', label: 'Organic matter factor', value: s => s },
      ...[search, recovery].flatMap((stats, i) => {
        const name = i ? 'Recovered' : 'Recreated'
        return [{ key: name + 'r', label: name + ' R²', num: true, value: (s: string) => fmt(stats.factors[patterns.indexOf(s)].r2, 3) },
          { key: name + 'mae', label: name + ' MAE', num: true, value: (s: string) => fmt(stats.factors[patterns.indexOf(s)].mae, 3) }]
      }),
    ]} />
    </>}
    <Crossplots rows={archiveOnly ? matched : subset} method={method} pair={pair} setPair={setPair} group={group} setGroup={setGroup}
      source={source} setSource={setSource} />
    {!focused && <h3>3. Apply both libraries to Addis Ababa</h3>}
    <div className="frame-controls">
      {!focused && archiveOnly && <Segmented label="Filters" options={groups} value={group} onChange={setGroup} />}
      {!focused && <Segmented label="Projection weights" options={modes} value={weight} onChange={setWeight}
        optionLabel={v => v === 'Alternative' ? run.alternative : v} />}
      <button className="btn" onClick={exportRows} disabled={!subset.length}>Export private comparison</button>
    </div>
    {(!focused || !archiveOnly) && <div className="frame-controls">
      <span className="frame-readout">{rows.length} eligible Addis filters · {matched.length} published · {data.additional.length} additional · {data.changed.length} changed dominant factor</span>
      <ChartGuide trigger="Filters and estimates" heading="Applying the two libraries">
        {inventory && <p>Of {inventory.eligible + inventory.blank + inventory.excluded + inventory.held} filters, we set aside {inventory.blank} blanks, {inventory.excluded} exclusions including the flat scan, and {inventory.held} held for review.</p>}
        <p>The comparison uses the full Addis file regardless of the Samples drawer. Both libraries use fixed profiles and conversions. The selected weights change the projected amplitudes. The saved joint fit stays the same.</p>
        <p>OM share divides each factor’s summed mass concentrations by the sum across all factors in the group. Changed dominant shows where the two fixed libraries disagree on the leading factor. A small difference can change the ranking.</p>
        <p>Spectral error divides the residual norm by the measured spectrum’s norm. The reference 95th percentile flags spectra for review. Additional filters have no published comparison.</p>
      </ChartGuide>
    </div>}
    {sample ? <>
      {!focused && <>
      <Readouts items={[
        { label: 'Sample dates', value: subset.length + ' filters', sub: subset[0].date + ' – ' + subset[subset.length - 1].date },
        { label: 'Recovered · within limit', value: count('residual') + ' / ' + subset.length },
        { label: method + ' · within limit', value: count('replayError') + ' / ' + subset.length },
        { label: 'Common spectral limit', value: pct(limit, 2), sub: 'Reference residual P95' },
      ]} />
      {plot([{ label: 'Recovered profiles', color: INK.accent, values: subset.map(s => s.reference) },
        { label: method + ' profiles', color: INK.warn, values: subset.map(s => s.projected) }])}
      <Timeline rows={subset} method={method} />
      </>}
      <div className="frame-controls">
        <Select label="Inspect sample" options={subset.map(s => s.id)} value={sample.id}
          optionLabel={v => v + ' · ' + subset.find(s => s.id === v)?.date} onChange={setPinned} />
        <span className="frame-readout">Spectral error · Recovered {pct(sample.residual, 2)} · {method} {pct(sample.replayError, 2)}</span>
        <button className="btn" onClick={() => setPinned(sample.id)}>Pin in gallery</button>
      </div>
      <DataTable rows={patterns} rowKey={s => s} columns={[
        { key: 'factor', label: 'Factor · µg/m³', value: s => s },
        ...[sample.archived, sample.joint, sample.reference, sample.projected].map((a, k) => ({
          key: String(k), label: ['Published', 'Recreated', 'Recovered', method + ' fixed'][k], num: true,
          value: (s: string) => a ? fmt(a[patterns.indexOf(s)], 3) : '—',
        })),
        { key: 'delta', label: 'Fixed − recovered', num: true, value: s => {
          const i = patterns.indexOf(s), delta = sample.projected[i] - sample.reference[i]
          return (delta > 0 ? '+' : '') + fmt(delta, 3)
        } },
      ]} />
      {!sample.archived && <p className="chart-note">— No published result for this filter.</p>}
    </> : <Empty>No filters in this cohort.</Empty>}
  </ChartFrame>
}
