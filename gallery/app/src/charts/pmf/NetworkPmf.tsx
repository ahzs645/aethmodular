import { ProfilePair } from './ProfilePair'
import { shapes } from '@/lib/pmfCompare'
import { TemporalPanel } from './TemporalPanel'
import { useEffect, useMemo, useRef, useState } from 'react'
import { scaleQuantize } from 'd3'
import { ChartGuide } from '@/components/ChartGuide'
import { ChartFrame, Empty, Segmented, Select } from '@/components/ChartFrame'
import { LoadState } from '@/components/ExportState'
import { HeatMatrix } from '@/components/HeatMatrix'
import { Readouts } from '@/components/Readouts'
import { ReviewLimit } from './ReviewLimit'
import { useFitHeight } from '@/lib/chartFit'
import { useColourScheme } from '@/lib/colourSchemes'
import { useExport } from '@/lib/data'
import { downloadBlob, downloadCsv } from '@/lib/export'
import { useFixedPmf } from '@/lib/fixedPmfSession'
import { fmt, pct } from '@/lib/format'
import { useHighlightActions } from '@/lib/highlight'
import { defaults, holdouts, sameOptions, summarize, type Experiment, type NetworkOptions } from '@/lib/networkPmf'
import { runNetwork } from '@/lib/networkWorkers'
import type { NonPm25 } from '@/lib/nonPm25'
import { budgets, losses, ranks, starts } from '@/lib/sitePmf'
import { INK } from '@/lib/theme'
import type { MetaFile } from '@/lib/types'
import { useSearchParam } from '@/lib/url'
import { FilePick } from './FixedProfiles'

const measures = ['Median error', '90th percentile', 'Gap to local', 'Within limit'] as const
const points = (v: number) => (v > 0 ? '+' : '') + fmt(100 * v, 2) + ' pp'
const range = (s: { date: string }[]) => s.length ? s[0].date + ' – ' + s[s.length - 1].date : 'No dates'

function Matrix({ experiment, meta, height, onRepeated }: { onRepeated: () => void; experiment: Experiment; meta: MetaFile; height: number | null }) {
  const { model, results, plan: { splits, start, end, omitted } } = experiment
  const { sites, options: o } = model
  const { mode, run, limit, weight, modes, setWeight, temporalRun } = useFixedPmf()
  const [measure, change] = useSearchParam<typeof measures[number]>('networkpmf.metric', measures[0], measures)
  const [source, setSource] = useSearchParam<string>('networkpmf.source', 'ETAD')
  const [target, setTarget] = useSearchParam<string>('networkpmf.target', 'ZAPR')
  const [compare, setCompare] = useSearchParam<'no' | 'single' | 'repeated'>('pair.open', 'no', ['no', 'single', 'repeated'])
  const [, setTraining] = useSearchParam<string>('temporal.source', 'ZAJB')
  const [, setTesting] = useSearchParam<string>('temporal.target', 'ZAPR')
  const [, setView] = useSearchParam<string>('pair.view', 'both', ['both', 'left', 'right'])
  const [, setDate] = useSearchParam<string>('pair.date', '')
  const { setPinned, pinnedId } = useHighlightActions()
  const i = Math.max(0, sites.indexOf(source)), j = Math.max(0, sites.indexOf(target))
  const a = splits[i], b = splits[j]
  const gap = measure === 'Gap to local', pass = measure === 'Within limit'
  const seq = useColourScheme('networkpmf', 'sequential', 'Blues')
  const div = useColourScheme('networkpmfgap', 'diverging')
  const palette = gap ? div : seq
  const cells = useMemo(() => sites.map((_, r) => sites.map((_, c) => summarize(results, r, c, mode, limit))),
    [sites, results, mode, limit])
  const value = (c: NonNullable<typeof cells[number][number]>) => gap ? c.delta : pass ? c.fraction : measure === 'Median error' ? c.median : c.p90
  const weak = sites.filter((_, c) => (cells[c][c]?.zero ?? 0) * 2 >= splits[c].test.length)
  const max = pass ? 1 : gap ? .10 : measure === 'Median error' ? .3 : .5
  const color = useMemo(() => scaleQuantize<string>().domain([gap ? -max : 0, max]).range(palette.stops), [gap, max, palette.stops.join()])
  const names = useMemo(() => new Map(meta.sites.map(s => [s.code, s.name])), [meta.sites])
  const label = (code: string) => names.has(code) && names.get(code) !== code ? code + ' · ' + names.get(code) : code
  const rows = useMemo(() => splits.map(({ site, train }, r) => {
    const l = results[r].library
    const flag = 'error' in l ? ' ×' : !l.trials[l.best].plateau ? ' †' : ''
    return { key: site, label: names.get(site) || site, suffix: train.length + (train.length < 20 ? '*' : '') + flag,
      tip: [site, train.length + ' trained', range(train)] }
  }), [splits, names, results])
  const columns = useMemo(() => splits.map(({ site, test }) => ({ key: site, label: site + ' · ' + test.length + (test.length < 10 ? '*' : ''),
    tip: [label(site), test.length + ' held out', range(test)] })), [splits, names])
  const library = results[i].library, selected = cells[i][j], local = cells[j][j]
  const scores = results[i].scores[mode]?.[j]
  const near = selected && scores ? b.test.reduce((best, _, k) =>
    Math.abs(scores[k] - selected.median) < Math.abs(scores[best] - selected.median) ? k : best, 0) : 0
  const pinned = b.test.findIndex(s => s.id === pinnedId)
  const index = pinned < 0 ? near : pinned
  const step = (n: number) => setPinned(b.test[(index + n + b.test.length) % b.test.length].id)
  const weighting = mode ? run!.alternative : weight
  const filename = 'PMF-transfer-' + model.digest.slice(0, 12)
  const save = () => downloadBlob(new Blob([JSON.stringify(model)], { type: 'application/json' }), filename + '.json')
  const csv = () => downloadCsv(['source', 'target', 'trained', 'train_first', 'train_last', 'tested', 'test_first', 'test_last',
    'median_relative_error', 'p90_relative_error', 'median_paired_gap', 'within_count', 'zero_fit_count', 'limit', 'scoring_weights',
    'holdout_percent', 'rank', 'loss', 'starts', 'sweep_cap', 'best_seed', 'steps', 'status', 'model_sha256'],
  splits.flatMap((s, r) => splits.map((t, c) => {
    const v = cells[r][c], l = results[r].library, trial = 'error' in l ? null : l.trials[l.best]
    return [s.site, t.site, s.train.length, s.train[0]?.date ?? null, s.train[s.train.length - 1]?.date ?? null,
      t.test.length, t.test[0].date, t.test[t.test.length - 1].date, v?.median ?? null, v?.p90 ?? null, v?.delta ?? null,
      v?.passed ?? null, v?.zero ?? null, limit, weighting, o.holdout, o.rank, o.loss, o.starts, o.budget, trial?.seed ?? null,
      trial?.steps ?? null, 'error' in l ? 'Unavailable' : trial?.plateau ? 'Plateau' : 'Sweep cap', model.digest]
  })), filename)
  const testCount = splits.reduce((sum, s) => sum + s.test.length, 0)
  const count = results.filter(r => r.scores.length).length
  return <>
    <div className="connected-readout">
      <strong>{count} of {sites.length} libraries · {count * sites.length} comparisons</strong>
      <span>{testCount} held out · {end - start} channels</span>
      <span>{o.rank} factors · {o.loss} · {o.starts} start{o.starts === '1' ? '' : 's'} · up to {o.budget} sweeps · latest {o.holdout}%</span>
    </div>
    <div className="frame-controls">
      <Segmented label="Show" options={measures} value={measure} onChange={change} />
      <Segmented label="Scoring weights" value={weight} options={modes} onChange={setWeight}
        optionLabel={v => v === 'Alternative' ? run!.alternative : v} />
      {pass && <ReviewLimit />}
    </div>
    <p className="chart-note">{pass ? 'Higher is better. Share with relative error ≤ ' + pct(limit, 2) + '. The Addis limits are exploratory across sites.'
      : gap ? 'Median paired difference in percentage points. Negative means lower error than the target’s own library. Colors saturate at ±10 pp.'
      : 'Lower is better. Relative spectral error in percent. Colors saturate at ' + pct(max) + '.'}
      {' '}Outlined diagonal cells use the target’s own earlier filters. Select any cell to inspect the pair.</p>
    <p className="chart-note">* Fewer than 20 training or 10 test filters · † Best start reached the sweep cap · × No usable library · Gray means unavailable.</p>
    {weak.length > 0 && <p className="chart-note"><strong>Check signal · {weak.join(', ')}</strong> · At least half the local tests fitted zero amplitude.
      Inspect blank correction and sample signal before interpreting these columns.</p>}
    <HeatMatrix ariaLabel="Single split transfer" rows={rows} columns={columns} keyboard center hover="cross" color={color} pinRowLabels colLabels="rotate"
      rowHeader="Trained at · n" colHeader="Tested at · held-out filters" rowLabelAlign="start" maxLabelWidth={160}
      gap={1} radius={2} labelSize={10} cellWidth={[29, 52]} selectedRow={i}
      cellHeight={height ? Math.max(19, Math.min(28, (height - 240) / sites.length)) : 23}
      format={v => fmt(100 * v, 0)}
      cell={(r, c) => {
        const cell = cells[r][c]
        const v = cell && value(cell)
        const l = results[r].library
        return { value: v, outline: r === c, stroke: r === i && c === j ? INK.accent : undefined,
          strokeWidth: r === i && c === j ? 2.5 : undefined,
          label: v == null ? null : fmt(100 * v, gap && Math.abs(v) < .1 ? 1 : 0),
          tip: [label(sites[r]) + ' → ' + label(sites[c]), splits[r].train.length + ' trained · ' + splits[c].test.length + ' tested',
            ...(cell ? [pct(cell.median, 2) + ' median · ' + pct(cell.p90, 2) + ' at P90',
              cell.delta == null ? 'Local comparison unavailable' : points(cell.delta) + ' vs local',
              cell.passed + ' within ' + pct(limit, 2) + ' · ' + cell.zero + ' zero fits'] : ['error' in l ? l.error : 'No scores'])] }
      }}
      onCell={(r, c) => { setSource(sites[r]); setTarget(sites[c]); setCompare('single') }}
      legend={{ scheme: palette.scheme, width: 190, ticks: 5, label: measure + (gap ? ' (pp)' : ' (%)'), format: v => fmt(v * 100, 0) }} />
    <div className="frame-controls">
      <Select label="Trained at" options={sites} optionLabel={label} value={a.site} onChange={setSource} />
      <Select label="Tested at" options={sites} optionLabel={label} value={b.site} onChange={setTarget} />
      <button className="btn" onClick={() => { setSource(b.site); setTarget(a.site) }}>Reverse pair</button>
      <button className="btn" onClick={() => setCompare('single')}>Compare profiles</button>
      <button className="btn" onClick={csv}>Export matrix CSV</button>
      <button className="btn" onClick={save}>Save private libraries</button>
    </div>
    {compare === 'single' && <ProfilePair meta={meta} codes={[a.site, b.site]} names={[names.get(a.site) ?? a.site, names.get(b.site) ?? b.site]}
      grid={Array.from(run!.grid.subarray(start, end))}
      list={[{ date: '', cutoff: '', counts: [a.train.length, b.train.length], left: shapes(library), right: shapes(results[j].library) }]}
      onClose={() => setCompare('no')} onRepeated={run?.archive || temporalRun ? () => {
        setTraining(a.site); setTesting(b.site); setView('both'); setDate(''); setCompare('repeated'); onRepeated()
      } : undefined} />}
    <p className="chart-note"><strong>{label(a.site)} → {label(b.site)}</strong> · {a.train.length} trained {range(a.train)} · {b.test.length} tested {range(b.test)}
      {(a.train.length < 20 || b.test.length < 10) && ' · Small sample, interpret cautiously.'}</p>
    {selected && scores && <>
      <Readouts items={[
        { label: 'Median error', value: pct(selected.median, 2), sub: a.site + ' profiles' },
        { label: 'Local median', value: local ? pct(local.median, 2) : '—', sub: b.site + ' profiles' },
        { label: 'Paired gap', value: selected.delta == null ? '—' : points(selected.delta), sub: 'Median of differences' },
        { label: '90th percentile', value: pct(selected.p90, 2) },
        { label: 'Within ' + pct(limit, 2), value: selected.passed + ' / ' + b.test.length },
        { label: 'Zero amplitude', value: selected.zero + ' / ' + b.test.length },
      ]} />
      <div className="frame-controls">
        <button className="btn" onClick={() => step(-1)}>Previous test</button>
        <span className="frame-readout">{b.test[index].id} · {b.test[index].date} · {a.site} {pct(scores[index], 2)}
          {local && ' · Local ' + pct(results[j].scores[mode][j][index], 2)}</span>
        <button className="btn" onClick={() => step(1)}>Next test</button>
        <button className="btn" onClick={() => step(0)}>Pin in gallery</button>
      </div>
    </>}
    {'error' in library && <p className="chart-note">{library.error}</p>}
    <div className="frame-controls">
      <span className="frame-readout">Model {model.digest.slice(0, 12)}</span>
      <ChartGuide trigger="Training and scoring" heading="Training and scoring">
        <p>We split the eligible PM2.5 filters by date at each site and kept ties together. We omitted {omitted.length} non-PM2.5 filters.</p>
        <p>Training uses reference blank errors. Scoring refits amplitudes only. Changing the limit updates flags. Similar spectra cannot identify local sources. Keep the libraries private because they contain derived spectra.</p>
        {!('error' in library) && <p>{a.site} training loss · {library.trials.map((t, k) => 'Seed ' + t.seed + ' ' + t.objective.toPrecision(6)
          + ' (' + t.steps + (t.plateau ? ' sweeps' : ' capped') + ')' + (k === library.best ? ' selected' : '')).join(' · ')}</p>}
      </ChartGuide>
    </div>
  </>
}

export function NetworkPmf({ meta }: { meta: MetaFile }) {
  const height = useFitHeight()
  const { run, loading, error, experiment, setExperiment } = useFixedPmf()
  const exclusions = useExport<NonPm25>(run ? 'non_pm25_filters.json' : null, f => !f?.ids ? 'Missing PM10 flags' : null)
  const [validation, setValidation] = useSearchParam<'Single' | 'Repeated'>('networkpmf.validation', 'Single', ['Single', 'Repeated'])
  const repeated = validation === 'Repeated'
  const [rank, setRank] = useSearchParam<typeof ranks[number]>('networkpmf.rank', defaults.rank, ranks)
  const [loss, setLoss] = useSearchParam<typeof losses[number]>('networkpmf.loss', defaults.loss, losses)
  const [holdout, setHoldout] = useSearchParam<typeof holdouts[number]>('networkpmf.holdout', defaults.holdout, holdouts)
  const [count, setCount] = useSearchParam<typeof starts[number]>('networkpmf.starts', defaults.starts, starts)
  const [budget, setBudget] = useSearchParam<typeof budgets[number]>('networkpmf.budget', defaults.budget, budgets)
  const requested: NetworkOptions = { rank, loss, holdout, starts: count, budget }
  const controller = useRef<AbortController | null>(null)
  const input = useRef<HTMLInputElement>(null)
  const [status, setStatus] = useState('')
  const [failure, setFailure] = useState('')
  const cancel = () => { controller.current?.abort(); setStatus('') }
  const start = async (file?: File | string) => {
    if (!run || !exclusions.data) return
    controller.current?.abort()
    const work = new AbortController()
    controller.current = work
    setFailure('')
    try {
      const result = await runNetwork(run, exclusions.data.ids, requested, work.signal, setStatus, file)
      if (!work.signal.aborted) {
        setExperiment(result)
        if (file instanceof File || (file && experiment)) {
          const o = result.model.options
          setRank(o.rank); setLoss(o.loss); setHoldout(o.holdout); setCount(o.starts); setBudget(o.budget)
        }
      }
    } catch (e) {
      if (!work.signal.aborted) setFailure(e instanceof Error ? e.message : 'Network comparison failed.')
    } finally {
      if (!work.signal.aborted) setStatus('')
    }
  }
  useEffect(() => {
    setFailure('')
    setStatus('')
    if (!repeated && run?.networkModel && exclusions.data && !experiment) void start(run.networkModel)
    return () => controller.current?.abort()
    // A new file can restore its own libraries. Editing controls must never launch a fit.
  }, [run, exclusions.data, repeated])
  const ready = run && exclusions.data
  return <ChartFrame id="networkpmf" title="How well do site profiles transfer?"
    subtitle="Rows learn from earlier filters. Each column tests all libraries on the same later filters. This experiment uses the full private file, independently of the Samples selection."
    controls={<>
      <Segmented label="Validation" options={['Single', 'Repeated'] as const} value={validation} onChange={setValidation} />
      <FilePick />
      {ready && <>
        <Segmented label="Factors" options={ranks} value={rank} onChange={setRank} />
        <Segmented label="Training loss" options={losses} value={loss} onChange={setLoss} />
        {!repeated && <Segmented label="Hold out latest" options={holdouts} value={holdout} onChange={setHoldout} optionLabel={v => v + '%'} />}
        <Segmented label="Starts" options={starts} value={count} onChange={setCount} />
        <Segmented label="Sweep cap" options={budgets} value={budget} onChange={setBudget} />
        {!repeated && (status ? <button className="btn" onClick={cancel}>Cancel</button> : <>
          <button className="btn" onClick={() => start()}>Fit all sites</button>
          <input ref={input} type="file" accept=".json" hidden aria-label="Private network libraries" onChange={e => {
            const f = e.target.files?.[0]
            if (f) void start(f)
            e.target.value = ''
          }} />
          <button className="btn" onClick={() => input.current?.click()}>Open libraries</button>
          {run.networkModel && <button className="btn" onClick={() => start(run.networkModel)}>Restore bundled fit</button>}
        </>)}
      </>}
    </>}>
    {error || loading || exclusions.error || exclusions.loading ? <LoadState what="PMF bundle and particle sizes" error={error || exclusions.error} />
      : !ready ? <Empty>Open a private .pmf file. Spectra and models stay in this browser.</Empty> : repeated ? <TemporalPanel meta={meta} key={run.version} requested={requested} excluded={exclusions.data!.ids} height={height}
        restore={o => { setRank(o.rank); setLoss(o.loss); setCount(o.starts); setBudget(o.budget) }} /> : <>
        {status && <p role="status" className="chart-note">{status} · Stay on this page until complete.</p>}
        {failure && <p role="alert" className="chart-note">{failure}</p>}
        {experiment && !sameOptions(requested, experiment.model.options) && <p className="chart-note"><strong>Pending settings.</strong> Fit all sites to apply them. Results below retain the settings shown.</p>}
        {experiment ? <Matrix onRepeated={() => setValidation('Repeated')} experiment={experiment} meta={meta} height={height} /> : !status &&
          <Empty>Choose Fit all sites to train in this browser. Use one start and 600 sweeps for a quick preview.</Empty>}
      </>}
  </ChartFrame>
}
