import { useMemo, useRef } from 'react'
import { ChartFrame, Empty, Segmented } from '@/components/ChartFrame'
import { ChartGuide } from '@/components/ChartGuide'
import { LoadState } from '@/components/ExportState'
import { useFitHeight } from '@/lib/chartFit'
import { downloadBlob, downloadCsv } from '@/lib/export'
import { baseFilterId } from '@/lib/filterId'
import { weightingId } from '@/lib/fixedPmf'
import { useFixedPmf } from '@/lib/fixedPmfSession'
import { pct } from '@/lib/format'
import { useHighlightActions } from '@/lib/highlight'
import { defaults, holdouts, sameOptions, summarize, type Experiment, type NetworkOptions } from '@/lib/networkPmf'
import { useNetworkRun } from '@/lib/networkSession'
import { shapes } from '@/lib/pmfCompare'
import { usePmfSites } from '@/lib/pmfSites'
import { measureIn, measures, measuresFor, pairVerdict, weakSignal, type Direction, type Measure } from '@/lib/pmfTransfer'
import type { MetaFile } from '@/lib/types'
import { useSearchParam } from '@/lib/url'
import { PairCard, points, useAllowedGap, usePair, type PairScore } from './PairCard'
import { describeFit, NeedsSites, RefitPanel, TileSettings, useFitSettings } from './PmfArea'
import { ProfilePair } from './ProfilePair'
import { TemporalPanel } from './TemporalPanel'
import { TransferMatrix } from './TransferMatrix'

const range = (s: { date: string }[]) => s.length ? s[0].date + ' – ' + s[s.length - 1].date : 'No dates'

/** The measure in view, shared by both modes; one that a mode cannot compute shows Median error there. */
export function MeasurePick({ repeated }: { repeated: boolean }) {
  const [measure, change] = useSearchParam<Measure>('networkpmf.metric', measures[0], measures)
  return <Segmented label="Show" options={measuresFor(repeated)} value={measureIn(repeated, measure)} onChange={change} />
}

function Matrix({ experiment, meta, height, onRepeated }: { onRepeated: () => void; experiment: Experiment; meta: MetaFile; height: number | null }) {
  const { model, results, plan: { splits, start, end, omitted } } = experiment
  const { sites, options: o } = model
  const { mode, run, limit, temporalRun, isPublic } = useFixedPmf()
  const { name, label } = usePmfSites()
  const [picked] = useSearchParam<Measure>('networkpmf.metric', measures[0], measures)
  const measure = measureIn(false, picked)
  const { source, target, setPair } = usePair()
  const [allowed] = useAllowedGap()
  const [compare, setCompare] = useSearchParam<'no' | 'yes'>('pair.compare', 'no', ['no', 'yes'])
  const [, setView] = useSearchParam<string>('pair.view', 'both', ['both', 'left', 'right'])
  const [, setDate] = useSearchParam<string>('pair.date', '')
  const { setPinned, pinnedId } = useHighlightActions()
  const i = Math.max(0, sites.indexOf(source)), j = Math.max(0, sites.indexOf(target))
  const a = splits[i], b = splits[j]
  const both = useMemo(() => [0, 1].map(w => sites.map((_, r) => sites.map((_, c) => summarize(results, r, c, w, limit)))),
    [sites, results, limit])
  const cells = both[mode]
  const weak = sites.map((_, c) => weakSignal(cells[c][c], splits[c].test.length))
  const rows = useMemo(() => splits.map(({ site, train }, r) => {
    const l = results[r].library
    const flag = 'error' in l ? ' ×' : !l.trials[l.best].plateau ? ' †' : ''
    return { key: site, label: name(site), suffix: train.length + (train.length < 20 ? '*' : '') + flag,
      tip: [label(site), train.length + ' trained', range(train)] }
  }), [splits, name, label, results])
  const columns = useMemo(() => splits.map(({ site, test }) => ({ key: site, label: site + ' · ' + test.length + (test.length < 10 ? '*' : ''),
    tip: [label(site), test.length + ' held out', range(test)] })), [splits, label])
  const ways = i === j ? [[i, j]] : [[i, j], [j, i]]
  const directions: Direction[] = ways.map(([r, c]) => {
    const visiting = both.map(w => w[r][c]), local = both.map(w => w[c][c])
    return { from: name(sites[r]), to: name(sites[c]), trained: splits[r].train.length, tested: splits[c].test.length,
      visiting: visiting.every(Boolean) ? visiting.map(v => ({ error: v!.median, gap: v!.delta, zero: v!.zero })) : null,
      local: local.every(Boolean) ? local.map(v => ({ error: v!.median, zero: v!.zero })) : null }
  })
  const scores: PairScore[] = ways.flatMap(([r, c]) => both.flatMap((w, k) => {
    const v = w[r][c]
    return v ? [{ from: sites[r], to: sites[c], mode: k, error: v.median, local: w[c][c]?.median ?? null, gap: v.delta, p90: v.p90, zero: v.zero,
      tests: splits[c].test.length, extra: 'within limit ' + v.passed + ' / ' + splits[c].test.length }] : []
  }))
  const library = results[i].library, selected = cells[i][j]
  const tests = results[i].scores[mode]?.[j]
  const near = selected && tests ? b.test.reduce((best, _, k) =>
    Math.abs(tests[k] - selected.median) < Math.abs(tests[best] - selected.median) ? k : best, 0) : 0
  const pin = pinnedId ? baseFilterId(pinnedId) : null
  const pinned = b.test.findIndex(s => baseFilterId(s.id) === pin)
  const index = pinned < 0 ? near : pinned
  const step = (n: number) => setPinned(b.test[(index + n + b.test.length) % b.test.length].id)
  const filename = 'PMF-transfer-' + model.digest.slice(0, 12)
  const save = () => downloadBlob(new Blob([JSON.stringify(model)], { type: 'application/json' }), filename + '.json')
  const csv = () => downloadCsv(['source', 'target', 'trained', 'train_first', 'train_last', 'tested', 'test_first', 'test_last',
    'median_relative_error', 'p90_relative_error', 'median_paired_gap', 'within_count', 'zero_fit_count', 'limit', 'scoring_weights',
    'holdout_percent', 'rank', 'loss', 'starts', 'sweep_cap', 'best_seed', 'steps', 'status', 'model_sha256'],
  splits.flatMap((s, r) => splits.map((t, c) => {
    const v = cells[r][c], l = results[r].library, trial = 'error' in l ? null : l.trials[l.best]
    return [s.site, t.site, s.train.length, s.train[0]?.date ?? null, s.train[s.train.length - 1]?.date ?? null,
      t.test.length, t.test[0].date, t.test[t.test.length - 1].date, v?.median ?? null, v?.p90 ?? null, v?.delta ?? null,
      v?.passed ?? null, v?.zero ?? null, limit, weightingId(run!, mode), o.holdout, o.rank, o.loss, o.starts, o.budget, trial?.seed ?? null,
      trial?.steps ?? null, 'error' in l ? 'Unavailable' : trial?.plateau ? 'Plateau' : 'Sweep cap', model.digest]
  })), filename)
  const testCount = splits.reduce((sum, s) => sum + s.test.length, 0)
  const count = results.filter(r => r.scores.length).length
  return <>
    <div className="connected-readout">
      <strong>{count} of {sites.length} libraries · {count * sites.length} comparisons</strong>
      <span>{testCount} held out · {end - start} channels</span>
      <span>{describeFit(o)} · latest {o.holdout}% held out</span>
    </div>
    <PairCard sites={sites} name={name} scores={scores} verdict={i === j ? null : pairVerdict(directions, Number(allowed) / 100)}
      onCompare={() => setCompare('yes')}>
      {selected && tests && <>
        <div className="frame-controls">
          <button className="btn" onClick={() => step(-1)}>Previous test</button>
          <span className="frame-readout">{b.test[index].id} · {b.test[index].date} · {name(a.site)} {pct(tests[index], 2)}
            {i !== j && cells[j][j] && ' · Local ' + pct(results[j].scores[mode][j][index], 2)}</span>
          <button className="btn" onClick={() => step(1)}>Next test</button>
          <button className="btn" onClick={() => step(0)}>Pin in gallery</button>
        </div>
        {pin && pinned < 0 && <p className="chart-note" role="status">The pinned filter {pin} is not among {name(b.site)}’s test filters. Showing {b.test[index].id}, the one nearest the median.</p>}
      </>}
      {'error' in library && <p className="chart-note">{library.error}</p>}
    </PairCard>
    <div className="frame-controls">
      <MeasurePick repeated={false} />
      <ChartGuide trigger="Reading the matrix" heading="Reading the matrix">
        <p>Outlined diagonal cells use the target’s own earlier filters. Select any cell to compare that pair.</p>
        <p>{measure === 'Within limit' ? 'Higher is better. Share with relative error ≤ ' + pct(limit, 2) + '. The Addis limits are exploratory across sites.'
          : measure === 'Gap to local' ? 'Median paired difference in percentage points. Negative means lower error than the target’s own library. Colors saturate at ±10 pp.'
          : 'Lower is better. Relative spectral error in percent. Colors saturate at ' + (measure === 'Median error' ? '30' : '50') + ' %.'}</p>
        <p>* Fewer than 20 training or 10 test filters · † Best start reached the sweep cap · × No usable library · Gray means unavailable.</p>
        <p>In a hatched column at least half the local tests fitted zero amplitude, so every library scores alike there. Inspect the blank correction and the sample signal first.</p>
      </ChartGuide>
    </div>
    <TransferMatrix label="Single split transfer" rows={rows} columns={columns} measure={measure} weak={weak} pair={[i, j]} height={height}
      value={(r, c) => {
        const cell = cells[r][c]
        return cell && (measure === 'Gap to local' ? cell.delta : measure === 'Within limit' ? cell.fraction : measure === 'Median error' ? cell.median : cell.p90)
      }}
      tip={(r, c) => {
        const cell = cells[r][c], l = results[r].library
        return [label(sites[r]) + ' → ' + label(sites[c]), splits[r].train.length + ' trained · ' + splits[c].test.length + ' tested',
          ...(cell ? [pct(cell.median, 2) + ' median · ' + pct(cell.p90, 2) + ' at P90',
            cell.delta == null ? 'Local comparison unavailable' : points(cell.delta) + ' vs local',
            cell.passed + ' within ' + pct(limit, 2) + ' · ' + cell.zero + ' zero fits'] : ['error' in l ? l.error : 'No scores'])]
      }}
      onPick={(r, c) => { setPair(sites[r], sites[c]); setCompare('yes') }} />
    {compare === 'yes' && <ProfilePair meta={meta} codes={[a.site, b.site]} names={[name(a.site), name(b.site)]}
      grid={Array.from(run!.grid.subarray(start, end))}
      list={[{ date: '', cutoff: '', counts: [a.train.length, b.train.length], left: shapes(library), right: shapes(results[j].library) }]}
      onClose={() => setCompare('no')} onRepeated={run?.archive || temporalRun ? () => { setView('both'); setDate(''); onRepeated() } : undefined} />}
    <div className="frame-controls">
      <button className="btn" onClick={csv}>Export matrix CSV</button>
      <button className="btn" onClick={save}>{isPublic ? 'Save libraries' : 'Save private libraries'}</button>
      <span className="frame-readout">Model {model.digest.slice(0, 12)}</span>
      <ChartGuide trigger="Training and scoring" heading="Training and scoring">
        <p>We split the eligible PM2.5 filters by date at each site and kept ties together. We omitted {omitted.length} non-PM2.5 filters.</p>
        <p>Training uses reference blank errors. Scoring refits amplitudes only. Changing the limit updates flags. Similar spectra cannot identify local sources. {!isPublic && 'Keep the libraries private because they contain derived spectra.'}</p>
        {!('error' in library) && <p>{name(a.site)} training loss · {library.trials.map((t, k) => 'Seed ' + t.seed + ' ' + t.objective.toPrecision(6)
          + ' (' + t.steps + (t.plateau ? ' sweeps' : ' capped') + ')' + (k === library.best ? ' selected' : '')).join(' · ')}</p>}
      </ChartGuide>
    </div>
  </>
}

export function NetworkPmf({ meta }: { meta: MetaFile }) {
  const height = useFitHeight()
  const { loading, error, isPublic, addisOnly, progress } = useFixedPmf()
  const [validation, setValidation] = useSearchParam<'Single' | 'Repeated'>('networkpmf.mode', 'Single', ['Single', 'Repeated'])
  const repeated = validation === 'Repeated'
  const { run, experiment, excluded, status, failure, start, cancel, ...flags } = useNetworkRun(!repeated)
  const { fit, restore, controls } = useFitSettings('networkpmf', defaults)
  const [holdout, setHoldout] = useSearchParam<typeof holdouts[number]>('networkpmf.holdout', defaults.holdout, holdouts)
  const requested: NetworkOptions = { ...fit, holdout }
  const preview: NetworkOptions = { ...requested, starts: '1', budget: '600' }
  const input = useRef<HTMLInputElement>(null)
  const open = async (file: File | string) => {
    const result = await start(requested, file)
    if (!result) return
    restore(result.model.options)
    setHoldout(result.model.options.holdout)
  }
  const ready = run && excluded && !addisOnly
  return <ChartFrame id="networkpmf" title="Do profiles learned at one site fit another?"
    subtitle="Rows learn from earlier filters. Each column tests all libraries on the same later filters. This experiment uses every site in the open scans or file, independently of the Samples selection."
    controls={<>
      <Segmented label="Validation" options={['Single', 'Repeated'] as const} value={validation} onChange={setValidation}
        optionLabel={v => v === 'Single' ? 'Single split' : 'Repeated windows'} />
      <TileSettings />
      {ready && !repeated && <>
        {status && <button className="btn" onClick={cancel}>Cancel</button>}
        <RefitPanel>
          {controls}
          <Segmented label="Hold out latest" options={holdouts} value={holdout} onChange={setHoldout} optionLabel={v => v + '%'} />
          <button className="btn primary" disabled={!!status} onClick={() => void start(requested)}>Fit all sites</button>
          <input ref={input} type="file" accept=".json" hidden aria-label="Private network libraries" onChange={e => {
            const f = e.target.files?.[0]
            if (f) void open(f)
            e.target.value = ''
          }} />
          <button className="btn" disabled={!!status} onClick={() => input.current?.click()}>Open libraries</button>
          {run.networkModel && <button className="btn" disabled={!!status} onClick={() => void open(run.networkModel!)}>Restore bundled fit</button>}
        </RefitPanel>
      </>}
    </>}>
    {loading && isPublic && !error ? <Empty>{progress || 'Reading the public scans…'}</Empty>
      : error || loading || flags.error || flags.loading ? <LoadState what="PMF bundle and particle sizes" error={error || flags.error} />
      : !ready ? <NeedsSites />
      : repeated ? <TemporalPanel meta={meta} key={run.version} requested={requested} fitControls={controls} excluded={excluded} height={height} restore={restore} /> : <>
        {status && <p role="status" className="chart-note">{status} · Stay on this page until complete.</p>}
        {failure && <p role="alert" className="chart-note">{failure}</p>}
        {experiment && !sameOptions(requested, experiment.model.options) && <p className="chart-note"><strong>Pending settings.</strong> Fit all sites under Refit to apply them. Results below retain the settings shown.</p>}
        {experiment ? <Matrix onRepeated={() => setValidation('Repeated')} experiment={experiment} meta={meta} height={height} /> : !status &&
          <Empty>
            <p>Each site needs its own library first. They are fitted in this browser, in about two minutes on a recent laptop.</p>
            <div className="frame-controls">
              <button className="btn primary" onClick={() => void start(requested)}>Fit all sites</button>
              <button className="btn" onClick={() => { restore(preview); void start(preview) }}>Quick preview</button>
            </div>
            <p>The preview uses one start and 600 sweeps, so its errors are a little high. Settings are under Refit.</p>
          </Empty>}
      </>}
  </ChartFrame>
}
