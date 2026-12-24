import { useEffect, useMemo, useRef, useState } from 'react'
import { ChartFrame, Empty, Segmented, Select } from '@/components/ChartFrame'
import { Panels } from '@/components/Panels'
import { BarRows } from '@/components/BarRows'
import { Key } from '@/components/Key'
import { Readouts } from '@/components/Readouts'
import { ChartGuide } from '@/components/ChartGuide'
import { pmfGap, displayWindows, ExpandedWindow } from './FixedProfiles'
import { SpectrumPlot } from '@/components/SpectrumPlot'
import { useFitHeight } from '@/lib/chartFit'
import { downloadBlob, downloadCsv } from '@/lib/export'
import { useFixedPmf, useProjectedRows } from '@/lib/fixedPmfSession'
import { baseFilterId, useHighlightActions } from '@/lib/highlight'
import {  type IdentifiedRun, type Projection } from '@/lib/fixedPmf'
import { budgets, losses, overlap, predict, ranks, screens, starts, trainingSet,
  type Comparison, type Settings, type Pair, type SiteModel } from '@/lib/sitePmf'
import { useSearchParam } from '@/lib/url'
import { fmt, pct } from '@/lib/format'
import { median } from '@/lib/stats'
import { INK } from '@/lib/theme'
import { RESEARCH_SERIES } from '@/lib/palettes'
import type { FilterRow, MetaFile } from '@/lib/types'
import { spectrumLines } from '@/lib/spectra'

const displays = ['Reconstruction', 'Residuals', 'Local profiles'] as const
const measures = ['Within limit', 'Median residual'] as const
type Props = { rows: FilterRow[]; meta: MetaFile; onAll?: () => void; onPlot?: (field: string) => void }
type Matched = { row: FilterRow; sample: Projection; pair: Pair }

function lines(run: IdentifiedRun, model: SiteModel, current: Matched | undefined, display: string) {
  const h = model.profiles.map(row => new Float64Array(row))
  if (display === 'Local profiles') return spectrumLines(model.grid, h.map((row, i) => {
    const peak = Math.max(...row)
    return { label: 'Factor ' + (i + 1), color: RESEARCH_SERIES[i], y: Array.from(row, v => v / peak) }
  }))
  if (!current) return []
  const { pair, sample } = current
  const { lo, hi } = overlap(sample, model)
  const wn = Array.from(run.grid.subarray(lo, hi))
  const observed = Array.from(sample.x.subarray(lo - sample.start, hi - sample.start))
  const addis = observed.map((_, j) => predict(run.profiles, pair.addisCoef, lo + j))
  const local = observed.map((_, j) => predict(h, pair.localCoef, lo + j - model.start))
  const errors = display === 'Residuals'
  const y = (f: number[]) => errors ? observed.map((v, j) => v - f[j]) : f
  return spectrumLines(wn, [
    ...errors ? [] : [{ label: 'Measured', color: INK.fit, y: observed }],
    { label: 'Addis', color: INK.accent, y: y(addis), dash: '5 3' },
    { label: model.options.site, color: INK.warn, y: y(local) },
  ])
}

function describe(items: Matched[], limit: number) {
  const a = items.map(s => s.pair.addis), b = items.map(s => s.pair.local)
  const count = (x: number[]) => x.filter(v => v <= limit + 1e-12).length
  return { n: items.length, reference: count(a), local: count(b), a: median(a), b: median(b),
    better: items.filter(s => s.pair.local < s.pair.addis).length }
}

function Results({ result, run, rows, onPlot }: Props & { result: Comparison; run: IdentifiedRun }) {
  const { model, pairs } = result
  const { options: o } = model
  const { mode, weight, limit, setComparison } = useFixedPmf()
  const { pinnedId, setPinned } = useHighlightActions()
  const eligible = useProjectedRows(rows)
  const [display, setDisplay] = useSearchParam<typeof displays[number]>('localpmf.display', displays[0], displays)
  const [measure, setMeasure] = useSearchParam<typeof measures[number]>('localpmf.measure', measures[0], measures)
  const [window, setWindow] = useSearchParam<string>('fixed.window', 'Full spectrum', Object.keys(displayWindows))
  const height = useFitHeight()
  const matched = useMemo(() => eligible.flatMap(item => {
    const pair = pairs.get(baseFilterId(item.sample.id))?.[mode]
    return pair ? [{ ...item, pair }] : []
  }), [eligible, pairs, mode])
  const { groups, stats } = useMemo(() => {
    const bySite = new Map<string, Matched[]>()
    for (const s of matched) {
      if (!bySite.has(s.row.code)) bySite.set(s.row.code, [])
      bySite.get(s.row.code)!.push(s)
    }
    const groups = [...bySite].map(([code, items]) => ({ code, items, ...describe(items, limit) }))
      .sort((a, b) => Number(b.code === o.site) - Number(a.code === o.site) || a.code.localeCompare(b.code))
    return { groups, stats: describe(matched, limit) }
  }, [matched, limit, o.site])
  const current = matched.find(s => s.row.id === baseFilterId(pinnedId ?? '')) ?? groups[0]?.items[0]
  const series = useMemo(() => lines(run, model, current, display), [run, model, current, display])
  const rates = measure === 'Within limit'
  const bars = groups.map(g => {
    const a = rates ? g.reference / g.n : g.a, b = rates ? g.local / g.n : g.b
    return { key: g.code, label: g.items[0].row.site, bars: [
      { key: 'Addis', value: a, color: INK.accent }, { key: o.site, value: b, color: INK.warn }],
      valueLabel: pct(a, 1) + ' / ' + pct(b, 1),
      tip: [g.items[0].row.site + ' · ' + g.n + ' pairs', 'Addis · ' + pct(a, 2), o.site + ' · ' + pct(b, 2),
        'Lower residual with ' + o.site + ' on ' + g.better + ' filters', 'Pin the first paired filter'] }
  })
  const trial = model.trials[model.best]
  const localGroup = groups.find(g => g.code === o.site)
  const filename = o.site + '-' + model.digest.slice(0, 12)
  const weighting = mode ? run.alternative : weight
  const save = () => downloadBlob(new Blob([JSON.stringify(model)], { type: 'application/json' }), filename + '.json')
  const csv = () => downloadCsv(['site', 'test_filters', 'addis_within', 'local_within', 'addis_median', 'local_median', 'lower_local',
    'residual_limit', 'weighting', 'training_site', 'through_year', 'factors', 'loss', 'screen', 'training_errors', 'starts', 'sweeps',
    'plateau', 'addis_model', 'site_model'], groups.map(g => [g.code, g.n, g.reference, g.local, g.a, g.b, g.better, limit,
    weighting, o.site, o.year, o.rank, o.loss, o.screen, o.blanks, o.starts, trial.steps, String(trial.plateau), run.version, model.digest]), filename)
  const step = (delta: number) => {
    const i = matched.findIndex(s => s.row.id === current?.row.id)
    setPinned(matched[(i + delta + matched.length) % matched.length].row.id)
  }
  return <>
    <div className="connected-readout">
      <strong>{o.site} · {model.digest.slice(0, 12)}</strong>
      <span>{o.rank} factors · {o.loss} · {o.blanks === 'Local' ? '13 Pretoria blanks' : 'Addis errors'}</span>
      <span>{model.used.length} trained through {o.year} · {model.screened} screened out</span>
      <span>{trial.steps} sweeps · {trial.plateau ? 'Objective plateau' : 'Iteration limit reached'}</span>
      <span>{fmt(result.elapsed / 1000, 2)} s in worker</span>
    </div>
    <div className="frame-controls">
      <Segmented label="By site" options={measures} value={measure} onChange={setMeasure} />
      <Segmented label="Spectrum" options={displays} value={display} onChange={setDisplay} />
      <Select label="Window" options={Object.keys(displayWindows)} value={window} onChange={setWindow} />
      <button className="btn" onClick={save}>Save private model</button>
      <button className="btn" disabled={!stats.n} onClick={csv}>Comparison CSV</button>
      <button className="btn quiet" onClick={() => setComparison(null)}>Clear fit</button>
    </div>
    {stats.n > 0 ? <Readouts items={[
      { label: 'Paired filters', value: stats.n, sub: groups.length + ' sites · ' + weighting },
      { label: 'Addis within limit', value: pct(stats.reference / stats.n, 1), sub: stats.reference + ' of ' + stats.n },
      { label: o.site + ' within limit', value: pct(stats.local / stats.n, 1), sub: stats.local + ' of ' + stats.n },
      { label: 'Later ' + o.site + ' filters', value: localGroup ? localGroup.reference + ' → ' + localGroup.local : '—',
        sub: localGroup ? 'Within limit · ' + localGroup.n + ' tested' : 'None in selection' },
      { label: 'Residual limit', value: pct(limit, 2), sub: 'Same rule for both fits' },
    ]} /> : <Empty>No test pairs in this selection. Include later filters or other sites.</Empty>}
    <Panels letters={false} panels={[
      { key: 'test', title: measure, min: 310, basis: 510, render: p => <>
        <div style={{ overflowY: 'auto', maxHeight: p.expanded ? undefined : Math.max(170, (height ?? 510) - 180) }}>
          <BarRows rows={bars} rowHeight={33} barHeight={23} maxLabelWidth={132} selected={current?.row.code}
            format={v => pct(v, 1)} domain={rates ? [0, 1] : undefined} axis={{ ticks: 4 }}
            onRow={r => { setPinned(groups.find(g => g.code === r.key)!.items[0].row.id)
              if (display === 'Local profiles') setDisplay('Reconstruction') }} />
        </div>
        <Key items={[{ label: 'Addis · 5', color: INK.accent, kind: 'bar' }, { label: o.site + ' · ' + o.rank, color: INK.warn, kind: 'bar' }]} />
      </> },
      { key: 'spectrum', title: display, note: display === 'Local profiles' ? 'Peak = 1' : current?.sample.id,
        min: 315, basis: 610, render: p => series.length ? <>
          {p.expanded && <ExpandedWindow />}
          <SpectrumPlot optionalRegions={pmfGap} width={p.width} height={p.expanded ? Math.max(260, Math.min(560, globalThis.innerHeight - 260)) : Math.max(190, (p.height ?? height ?? 380) - 90)}
            series={series} hover="readout" window={displayWindows[window]} includeZero zeroLine={display === 'Residuals'}
            yLabel={display === 'Local profiles' ? 'Relative to peak' : 'Absorbance'} readoutFormat={v => fmt(v, 6)} />
          <Key items={series.map(s => ({ label: s.id, color: s.color, kind: s.dash ? 'dash' : 'line' }))} />
        </> : <Empty>Select Local profiles to see the fitted spectra.</Empty> },
    ]} />
    {current && display !== 'Local profiles' && <div className="frame-controls">
      <button className="btn" onClick={() => step(-1)}>Previous pair</button>
      <span className="frame-readout">{current.sample.id} · Addis {pct(current.pair.addis, 2)} · {o.site} {pct(current.pair.local, 2)}</span>
      <button className="btn" onClick={() => step(1)}>Next pair</button>
      {onPlot && <button className="btn" onClick={() => { setPinned(current.row.id); onPlot(o.site + ' residual (paired)') }}>Compare residuals</button>}
    </div>}
    {current && pinnedId && current.row.id !== baseFilterId(pinnedId) &&
      <p className="chart-note">The pinned filter is outside the test set. Showing {current.sample.id}.</p>}
    <ChartGuide trigger={'Training diagnostics · ' + model.trials.length + ' starts'} heading="Training diagnostics">
      <p>Both libraries use the same observed channels and scoring weights. The comparison excludes archived Addis filters and all {o.site} filters through {o.year}. Select a bar to pin a test filter. {o.rank !== '5' && 'Different factor counts can affect reconstruction quality.'}</p>
      {model.trials.map((t, i) => <p key={t.seed} className="chart-note">Seed {t.seed} · objective {t.objective.toPrecision(7)} · {t.steps} sweeps · {t.plateau ? 'objective plateau' : 'iteration limit'}{i === model.best && ' · lowest training loss'}</p>)}
      <p className="chart-note">The training loss alone selects the start. A plateau does not prove uniqueness. Local shapes have no validated mass conversions. Saved models include derived spectra and training IDs. Keep these files private.</p>
    </ChartGuide>
  </>
}

export function SitePmf(props: Props) {
  const { run, codes, revision, comparison, setComparison, modes, weight, setWeight } = useFixedPmf()
  const [openSaved] = useSearchParam<'0' | '1'>('localpmf.saved', '0', ['0', '1'])
  const [site, setSite] = useSearchParam<string>('localpmf.site', 'ZAPR')
  const [year, setYear] = useSearchParam<string>('localpmf.year', '2023')
  const [rank, setRank] = useSearchParam<typeof ranks[number]>('localpmf.rank', '5', ranks)
  const [loss, setLoss] = useSearchParam<typeof losses[number]>('localpmf.loss', 'Quadratic', losses)
  const [screen, setScreen] = useSearchParam<typeof screens[number]>('localpmf.screen', screens[0], screens)
  const [budget, setBudget] = useSearchParam<typeof budgets[number]>('localpmf.budget', '600', budgets)
  const [count, setCount] = useSearchParam<typeof starts[number]>('localpmf.starts', '3', starts)
  const [pool, setPool] = useSearchParam<'Reference' | 'Local'>('localpmf.pool', 'Local', ['Reference', 'Local'])
  const choices = codes.filter(c => c !== 'ETAD')
  const available = choices.includes(site)
  const local = !!run?.pretoria && site === 'ZAPR'
  const settings = useMemo<Settings>(() => ({ site, year, rank, loss, screen, budget, starts: count, blanks: local ? pool : 'Reference' }),
    [site, year, rank, loss, screen, count, budget, local, pool])
  const years = useMemo(() => [...new Set([...(run?.byId.values() ?? [])].filter(s => s.id.startsWith(site + '-'))
    .map(s => s.date.slice(0, 4)))].sort(), [run, site])
  const train = useMemo(() => run && available && years.includes(year) ? trainingSet(run, settings) : null, [run, available, years, settings, year])
  const changeSite = (code: string) => {
    setSite(code)
    const dates = [...new Set([...(run?.byId.values() ?? [])].filter(s => s.id.startsWith(code + '-')).map(s => s.date.slice(0, 4)))].sort()
    if (dates.length && !dates.includes(year)) setYear(dates[Math.max(0, dates.length - 2)])
  }
  const active = useRef<Worker | null>(null)
  const input = useRef<HTMLInputElement>(null)
  const [message, setMessage] = useState('')
  const [error, setError] = useState('')
  const stop = () => { active.current?.terminate(); active.current = null; setMessage('') }
  useEffect(() => {
    setMessage(''); setError('')
    return () => { active.current?.terminate(); active.current = null }
  }, [revision])
  const launch = (file?: File) => {
    if (!run || active.current) return
    setError('')
    setMessage(file ? 'Checking model…' : 'Starting fit…')
    const worker = new Worker(new URL('../../lib/sitePmf.worker.ts', import.meta.url), { type: 'module' })
    active.current = worker
    worker.onmessage = ({ data }) => {
      if (active.current !== worker) return
      if (data.message) { setMessage(data.message); return }
      stop()
      if (data.error) { setError(data.error); return }
      const result: Comparison = data.result
      const o = result.model.options
      setComparison(result)
      if (file) {
        setSite(o.site); setYear(o.year); setRank(o.rank); setLoss(o.loss); setScreen(o.screen)
        setPool(o.blanks); setBudget(o.budget ?? '600'); setCount(o.starts)
      }
    }
    worker.onerror = () => { if (active.current === worker) { stop(); setError('Could not run the local fit.') } }
    worker.postMessage({ run, options: settings, file })
  }
  const showSaved = () => { if (run?.siteModel) launch(new File([run.siteModel], 'site.json')) }
  // A comparison link can reopen the bundle's saved fit. Never start training from a URL.
  useEffect(() => {
    if (openSaved === '1' && run?.siteModel && !comparison) showSaved()
  }, [openSaved, run])
  const jumped = useRef(false)
  useEffect(() => {
    if (openSaved !== '1' || jumped.current || !comparison) return
    const frame = requestAnimationFrame(() => {
      input.current?.closest('[data-chart-key]')?.scrollIntoView({ block: 'center' })
      jumped.current = true
    })
    return () => cancelAnimationFrame(frame)
  }, [openSaved, comparison])
  const changed = comparison && (Object.keys(settings) as (keyof Settings)[]).some(k => comparison.model.options[k] !== settings[k])
  const label = (v: string) => v === 'ZAPR' ? 'Pretoria · ZAPR' : props.meta.sites.find(s => s.code === v)?.name ?? v
  const disabled = !train || train.rows.length < 2 * Number(rank) || !run?.version
  return <ChartFrame id="sitepmf" title="Compare site profiles with Addis"
    subtitle="Fit local spectral shapes from signed scans in the private file. The gallery selection controls testing only. A close fit does not identify a local source."
    controls={run && <>
      {!!choices.length && <Select label="Train at" options={choices} value={available ? site : ''} optionLabel={label} onChange={changeSite} />}
      {!!years.length && <Select label="Train through" value={years.includes(year) ? year : ''} options={years} onChange={setYear} />}
      <Segmented label="Factors" options={ranks} value={rank} onChange={setRank} />
      <Segmented label="Loss" options={losses} value={loss} onChange={setLoss} />
      <Segmented label="Organic signal" options={screens} value={screen} onChange={setScreen} />
      {local && <Segmented label="Training errors" options={['Local', 'Reference'] as const} value={pool} onChange={setPool}
        optionLabel={v => v === 'Local' ? '13 Pretoria blanks' : 'Addis'} />}
      <Segmented label="Starts" options={starts} value={count} onChange={setCount} />
      <Segmented label="Max sweeps" options={budgets} value={budget} onChange={setBudget} />
      {message ? <button className="btn" onClick={stop}>Cancel fit</button> :
        <button className="btn primary" disabled={disabled} onClick={() => launch()}>Fit site profiles</button>}
      {run.siteModel && <button className="btn" disabled={!!message} onClick={showSaved}>Use saved fit</button>}
      <input type="file" aria-label="Private site model" hidden ref={input} accept=".json" onChange={e => {
        const file = e.target.files?.[0]
        if (file) launch(file)
        e.target.value = ''
      }} />
      <button className="btn" disabled={!!message} onClick={() => input.current?.click()}>Open model</button>
      {props.onAll && <button className="btn" onClick={props.onAll}>Test all sites</button>}
      <Segmented label="Score both with" options={modes} value={weight} onChange={setWeight} optionLabel={v => v === 'Reference' ? v : run.alternative} />
    </>}>
    {!run ? <Empty>Open a private PMF bundle in Fixed profiles first.</Empty> : <>
      <p className="chart-note">
        {(!comparison || changed) && (train ? train.rows.length + ' training filters through ' + year + ' · ' + train.screened + ' below the signal screen. ' : 'Select a training site and year. ')}
        {disabled && train && 'Choose a longer period or fewer factors. '}
        {!local && 'Training uses Addis blank errors. '}
        {site === 'ZAPR' && <>Exploratory Pretoria fit. The available cohort differs from the <a href="https://escholarship.org/uc/item/0nm8n2xr" target="_blank" rel="noopener noreferrer">published study</a>. </>}
        {changed && <strong>Settings changed. Fit again to replace the results shown below.</strong>}
      </p>
      {message && <p role="status">{message}</p>}
      {error && <p role="alert">{error}</p>}
      {comparison && <Results {...props} run={run} result={comparison} />}
    </>}
  </ChartFrame>
}
