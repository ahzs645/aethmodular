import { ProfilePair } from './ProfilePair'
import { sliceWindows, unpackWindows } from '@/lib/pmfArchive'
import { snapshots } from '@/lib/pmfCompare'
import type { MetaFile } from '@/lib/types'
import { ChartGuide } from '@/components/ChartGuide'
import { useEffect, useMemo, useRef, useState, type ReactNode } from 'react'
import { haversineKm } from '@pgmaps/geo-toolkit/calculations'
import { Empty, Segmented, Select } from '@/components/ChartFrame'
import { DataTable } from '@/components/DataTable'
import { useLoaded } from '@/lib/data'
import { usePmfSites, type PmfSite as Site } from '@/lib/pmfSites'
import { measureIn, measures, weakSignal, windowVerdict, type Measure } from '@/lib/pmfTransfer'
import { readStudies } from '@/lib/temporalStudies'
import { MeasurePick } from './NetworkPmf'
import { PairCard, points as pp, useAllowedGap, usePair, type PairScore } from './PairCard'
import { describeFit, RefitPanel } from './PmfArea'
import { TransferMatrix } from './TransferMatrix'
import { downloadBlob, downloadCsv } from '@/lib/export'
import { useFixedPmf } from '@/lib/fixedPmfSession'
import { weightingId } from '@/lib/fixedPmf'
import { fmt, pct } from '@/lib/format'
import type { NetworkOptions } from '@/lib/networkPmf'
import { runTemporal } from '@/lib/networkWorkers'
import { encodeProfiles, assessPair, durations, histories, gaps, month, monthNumber, preset, screenPair, summarizePeriods, transferRule,
  temporalDefaults, type Pair, type Temporal, type TimingSettings, type WindowProfiles } from '@/lib/temporalPmf'
import { useSearchParam } from '@/lib/url'

const minimums = ['2', '3', '4', '6'] as const
function nearby(sites: string[], meta: Map<string, Site>) {
  const pairs: Pair[] = []
  sites.forEach((a, i) => sites.forEach((b, j) => {
    const p = meta.get(a), q = meta.get(b)
    if (i >= j || !p || !q || ![p.lat, p.lon, q.lat, q.lon].every(Number.isFinite)) return
    const km = haversineKm(p.lat, p.lon, q.lat, q.lon)
    if (km <= 500) pairs.push({ a: i, b: j, km })
  }))
  return pairs
}

function Results({ data, saved, name, height, profiles, meta }: { profiles?: WindowProfiles; meta: MetaFile; data: Temporal; saved: Temporal[]; name: (code: string) => string; height: number | null }) {
  const { sites, periods, pairs, options } = data
  const { mode, run } = useFixedPmf()
  const [picked] = useSearchParam<Measure>('networkpmf.metric', measures[0], measures)
  const metric = measureIn(true, picked)
  const [selected, setSelected] = useSearchParam<string>('temporal.period', 'All windows')
  const { source, target, setPair } = usePair()
  const [limit] = useAllowedGap()
  const [minimum, setMinimum] = useSearchParam<typeof minimums[number]>('temporal.minimum', '3', minimums)
  const i = Math.max(0, sites.indexOf(source)), j = Math.max(0, sites.indexOf(target))
  const pick = (a: number, b: number) => setPair(sites[a], sites[b])
  const [compare, setCompare] = useSearchParam<'no' | 'yes'>('pair.compare', 'no', ['no', 'yes'])
  const [, setDate] = useSearchParam<string>('pair.date', '')
  const [, setView] = useSearchParam<string>('pair.view', 'both', ['both', 'left', 'right'])
  const [, setBase] = useSearchParam<string>('pair.baseline', '')
  const open = () => { setDate(''); setView('both'); setBase(''); setCompare('yes') }
  const history = useMemo(() => profiles && compare === 'yes' ? snapshots(data, profiles, i, j) : [], [data, profiles, i, j, compare])
  const period = periods.find(p => p.first === selected)
  const list = useMemo(() => period ? [period] : periods, [period, periods])
  const missing = sites.flatMap((site, k) => list.some(p => p.rows[k]) ? [] :
    [{ site, most: Math.max(...list.map(p => p.train[k])) }])
  const both = useMemo(() => [0, 1].map(w => sites.map((_, a) => sites.map((_, b) => summarizePeriods(list, a, b, w)))), [sites, list])
  const cells = both[mode]
  const weak = sites.map((_, c) => weakSignal(cells[c][c], cells[c][c]?.n ?? 0))
  const assessments = useMemo(() => pairs.map((pair, k) => ({ ...assessPair(data, k, Number(limit) / 100, Number(minimum)), km: pair.km }))
    .sort((x, y) => y.support - x.support || y.windows - x.windows), [data, pairs, limit, minimum])
  const sensitivity = useMemo(() => durations.flatMap(m => {
    const t = saved.find(s => s.options.months === m && s.options.first === options.first && s.options.last === options.last &&
      s.options.gap === options.gap && s.options.history === options.history && s.options.rank === options.rank &&
      s.options.loss === options.loss && s.options.budget === options.budget && s.options.starts === options.starts)
    if (!t) return []
    const byPair = t.pairs.map((_, k) => assessPair(t, k, Number(limit) / 100, Number(minimum)))
    return [{ key: 'months' + m, label: m + ' mo', num: true, value: (r: typeof assessments[number]) => {
      const found = byPair.find(x => x.a === r.a && x.b === r.b)
      if (!found?.windows) return '—'
      const score = found.support + ' / ' + found.windows
      return found.label === 'Candidate' ? <strong>{score} ✓</strong> : score
    } }]
  }), [saved, options, limit, minimum])
  const pair = assessments.find(r => (r.a === i && r.b === j) || (r.a === j && r.b === i))
  const rows = useMemo(() => sites.map((s, r) => ({ key: s, label: name(s), suffix: s,
    tip: [name(s), (cells[r][r]?.windows ?? 0) + ' local tests by window'] })), [sites, name, cells])
  const screen = useMemo(() => i === j ? null : pair ?? screenPair(data, i, j, null, Number(limit) / 100, Number(minimum)), [data, pair, i, j, limit, minimum])
  const ways = i === j ? [[i, j]] : [[i, j], [j, i]]
  const scores: PairScore[] = ways.flatMap(([r, c]) => both.flatMap((w, k) => {
    const v = w[r][c]
    return v ? [{ from: sites[r], to: sites[c], mode: k, error: v.median, local: w[c][c]?.median ?? null, gap: v.gap, p90: v.p90, zero: v.zero,
      tests: v.n, extra: v.windows + ' windows, ' + v.capped + ' capped' }] : []
  }))
  const exportData = () => {
    const columns = ['start','end_exclusive','train_start','train_end_exclusive','source','target','train_n','test_n','scoring_weight',
      'median_error','p90_error','paired_gap','zero_fits','seed','steps','plateau','rank','loss','starts','budget','study']
    const values: (string | number | null)[][] = []
    for (const p of periods) p.rows.forEach((r, a) => {
      const group = pairs[a - sites.length]
      const src = group ? sites[group.a] + '+' + sites[group.b] : sites[a]
      const n = group ? p.train[group.a] + p.train[group.b] : p.train[a]
      r?.cells.forEach((c, b) => c?.forEach((v, w) => values.push([p.first, p.end, p.from, p.cut, src, sites[b], n,
        p.test[b], weightingId(run!, w), v.error, v.p90, v.gap, v.zero, r.seed, r.steps, String(r.plateau),
        options.rank, options.loss, options.starts, options.budget, data.digest])))
    })
    downloadCsv(columns, values, 'PMF-windows-' + data.digest.slice(0, 12))
  }
  const exportPairs = () => downloadCsv(['site_a','site_b','km','start','end_exclusive','status','min_windows','gap_allowance_pp',
    'train_a','train_b','test_a','test_b','eligible','stable','local_ok','transfer_ok','pool_ok','pass','study'],
  assessments.flatMap(r => r.details.map(d => [sites[r.a], sites[r.b], r.km, d.p.first, d.p.end, r.label, minimum, limit,
    d.p.train[r.a], d.p.train[r.b], d.p.test[r.a], d.p.test[r.b], String(d.eligible),
    d.eligible ? String(!d.capped && !!d.p.rows[r.pool]) : null, String(d.local), String(d.transfer), String(d.pooled),
    String(d.pass), data.digest])), 'PMF-regional-' + data.digest.slice(0, 12))
  const recent = saved.find(t => t.recent)?.recent?.filter(r => r.site === sites[j])
  return <>
    <div className="connected-readout">
      <strong>{periods.length} test window{periods.length !== 1 && 's'} · {sites.length} sites</strong>
      <span>{options.first} to {options.last} · {options.months} months per test · {options.history === 'All earlier' ? 'Expanding history' : options.history + ' months of history'} · {options.gap} month{options.gap !== '1' && 's'} skipped</span>
      <span>{describeFit(options)}</span>
      <span>{data.failures} failed fits · {data.digest.slice(0, 12)}</span>
    </div>
    <PairCard sites={sites} name={name} scores={scores} verdict={screen && windowVerdict(screen, !!pair, Number(minimum))} onCompare={profiles ? open : undefined}>
      {!profiles && <p className="chart-note">Run or open window profiles to compare the fitted shapes.</p>}
    </PairCard>
    <h3>Regional profile checks</h3>
    <div className="frame-controls">
      <Segmented label="Minimum windows" value={minimum} options={minimums} onChange={setMinimum} />
      <button className="btn" onClick={exportPairs}>Export regional checks</button>
      <button className="btn" onClick={exportData}>Export window scores</button>
    </div>
    <div className="frame-controls"><span className="frame-readout">Within 500 km · Pass ≥75% of eligible windows</span>
      <ChartGuide trigger="Regional criteria" heading="Regional profile checks"><p> Each site needs {transferRule.train} training and {transferRule.test} test filters that window. Both transfer directions and the pooled fit at each site must stay within the allowed gap ({limit} percentage points of local error) under both weightings. All median errors must be ≤15%, fewer than half of fits can be zero and all selected starts must reach a plateau. Candidates pass at least 75% of eligible windows. This exploratory screen keeps individual libraries intact.</p></ChartGuide></div>
    {assessments.length ? <DataTable rows={assessments} rowKey={r => sites[r.a] + sites[r.b]} highlight={r => r === pair}
      columns={[
        { key: 'site', label: 'Compare a pair', value: r => <button className="btn quiet" onClick={() => pick(r.a, r.b)}>{name(sites[r.a])} ↔ {name(sites[r.b])}</button> },
        { key: 'km', label: 'km', num: true, value: r => fmt(r.km, 0) },
        ...(sensitivity.length > 1 ? sensitivity : [{ key: 'tests', label: 'Passed / eligible', num: true, value: (r: typeof assessments[number]) => r.support + ' / ' + r.windows }]),
        { key: 'check', label: options.months + ' mo decision', value: r => <strong>{r.label}</strong> },
        { key: 'capped', label: options.months + ' mo capped', num: true, value: r => r.details.filter(d => d.eligible && d.capped).length },
      ]} /> : <p className="chart-note">No nearby pairs with known coordinates in this batch.</p>}
    {sensitivity.length > 1 && <p className="chart-note">Passed / eligible windows · ✓ meets the screening rule · A dash means no eligible overlap. These schedules reuse filters. Counts across columns cannot be added as independent evidence.</p>}
    <h3>Transfer across the network</h3>
    <div className="frame-controls">
      <MeasurePick repeated />
      <Select label="Test period" options={['All windows', ...periods.map(p => p.first)]} value={period?.first ?? 'All windows'}
        optionLabel={s => { const p = periods.find(x => x.first === s); return p ? s + ' to ' + month(monthNumber(p.end) - 1) : s }} onChange={setSelected} />
    </div>
    <div className="frame-controls">
      <span className="frame-readout">{sites.length - missing.length} of {sites.length} sites fitted · {metric === 'Gap to local'
        ? 'Negative gaps favor the visiting profiles' : metric === 'Test windows' ? 'Windows with scores' : 'Lower error is better'}</span>
      {profiles && <span className="frame-readout">Select a cell to compare profiles</span>}
      <ChartGuide trigger="Coverage and colors" heading="Heatmap coverage and colors">
        <p>{period ? 'Train before ' + period.cut + '.' : 'Each window gets equal weight.'} A site counts as fitted if it supplied a library in at least one displayed window. Each fit needs at least {2 * Number(options.rank)} earlier filters for {options.rank} factors and a test filter somewhere in the network.</p>
        {!!missing.length && <p><strong>Sites without a fit</strong> · Maximum earlier filters across the displayed windows</p>}
        {!!missing.length && <ul>{missing.map(({ site, most }) => <li key={site}>{name(site)} · {most}</li>)}</ul>}
        <p>{metric === 'Gap to local' ? 'The median paired error difference is in percentage points. Colors stop at ±10 pp. A gap requires a local fit and a visiting fit on the same filters.'
          : metric === 'Test windows' ? 'Each cell counts windows with a fitted source and target tests.' : 'Cells show the median of window summaries in percent. Colors stop at ' + (metric === 'Median error' ? '30' : '50') + ' %.'}</p>
        <p>In a hatched column at least half the local tests fitted zero amplitude, so every library scores alike there.</p>
        <p>A dash means unavailable. The diagonal uses local earlier filters. Choosing a test period changes the heatmap only.</p>
      </ChartGuide>
    </div>
    <TransferMatrix label="Transfer by test window" rows={rows} columns={sites} measure={metric} windows={list.length} weak={weak} pair={[i, j]} height={height}
      value={(a, b) => {
        const c = cells[a][b]
        return c && (metric === 'Gap to local' ? c.gap : metric === 'Test windows' ? c.windows : metric === 'Median error' ? c.median : c.p90)
      }}
      tip={(a, b) => {
        const c = cells[a][b]
        return [name(sites[a]) + ' → ' + name(sites[b]), ...(c ? [c.n + ' filters in ' + c.windows + ' windows',
          pct(c.median, 2) + ' median · ' + pct(c.p90, 2) + ' P90', pp(c.gap) + ' across ' + c.paired + ' paired windows',
          c.capped + ' capped · ' + c.zero + ' zero fits'] : ['No usable earlier fit or later filters'])]
      }}
      onPick={(r, c) => { pick(r, c); if (profiles) open() }} />
    {compare === 'yes' && profiles && !!history.length && <ProfilePair
      codes={[sites[i], sites[j]]} names={[name(sites[i]), name(sites[j])]} initial={period?.first}
      list={history} grid={profiles.grid} meta={meta} onClose={() => setCompare('no')} />}
    <h3>{name(sites[i])} → {name(sites[j])} · Window history</h3>
    <p className="chart-note">Gaps are paired differences against the target’s own earlier library. {pair ? 'Pooled profiles use earlier filters from both sites, counting each filter once. Status checks both weights.' : 'Pooled fits are available for nearby pairs.'} Dashes mean unavailable.</p>
    <DataTable rows={periods} rowKey={p => p.first} highlight={p => p === period} columns={[
      { key: 'start', label: 'Test start', value: p => <button className="btn quiet" onClick={() => setSelected(p === period ? 'All windows' : p.first)}>{p.first}</button> },
      { key: 'n', label: 'Train / test', num: true, value: p => p.train[i] + ' / ' + p.test[j] },
      { key: 'local', label: 'Local', num: true, value: p => { const x = p.rows[j]?.cells[j]?.[mode]; return x ? pct(x.error, 2) : '—' } },
      { key: 'visit', label: 'Visiting', num: true, value: p => { const x = p.rows[i]?.cells[j]?.[mode]; return x ? pct(x.error, 2) : '—' } },
      { key: 'gap', label: 'Gap', num: true, value: p => pp(p.rows[i]?.cells[j]?.[mode].gap) },
      { key: 'other', label: 'Reverse gap', num: true, value: p => pp(p.rows[j]?.cells[i]?.[mode].gap) },
      { key: 'pool', label: 'Pool gap', num: true, value: p => pair ? pp(p.rows[pair.pool]?.cells[j]?.[mode].gap) : '—' },
      { key: 'outcome', label: 'Regional check', value: p => {
        const d = pair?.details.find(r => r.p === p)
        if (!d) return '—'
        if (!d.eligible) return 'Limited samples'
        return d.pass ? 'Pass' : [d.capped && 'Capped', !d.local && 'Local', !d.transfer && 'Transfer', !d.pooled && 'Pool'].filter(Boolean).join(' · ')
      } },
    ]} />
    {recent?.length ? <>
      <h3>{name(sites[j])} · Two most recent dates</h3>
      <ChartGuide trigger="About these dates" heading="Two most recent dates"><p>Separate local checks at all 28 sites. Choose a different test site above to switch. Five factors, quadratic loss, three starts and a 6,000-sweep cap stay fixed. Each test uses all earlier dates. These small tests overlap other windows and never count towards a regional recommendation.</p></ChartGuide>
      <DataTable rows={recent} rowKey={r => r.date} columns={[
        { key: 'date', label: 'Test date', value: r => r.date },
        { key: 'train', label: 'Trained', num: true, value: r => r.train },
        { key: 'test', label: 'Tested', num: true, value: r => r.test },
        { key: 'reference', label: 'Reference error', num: true, value: r => pct(r.reference, 2) },
        { key: 'alt', label: run!.alternative + ' error', num: true, value: r => pct(r.alternative, 2) },
        { key: 'stop', label: 'Training', value: r => r.plateau ? 'Plateau' : 'Capped' },
      ]} />
    </> : null}
  </>
}

export function TemporalPanel({ requested, fitControls, excluded, height, restore, meta }: {
  meta: MetaFile; fitControls: ReactNode
  restore: (options: TimingSettings) => void
  requested: NetworkOptions; excluded: Readonly<Record<string, string>>; height: number | null
}) {
  const { run, revision, temporalRun, setTemporalRun } = useFixedPmf()
  const { sites: names, name, ...index } = usePmfSites()
  const [months, setMonths] = useSearchParam<typeof durations[number]>('temporal.months', '3', durations)
  const [history, setHistory] = useSearchParam<typeof histories[number]>('temporal.history', 'All earlier', histories)
  const [gap, setGap] = useSearchParam<typeof gaps[number]>('temporal.gap', '0', gaps)
  const [first, setFirst] = useSearchParam<string>('temporal.first', temporalDefaults.first)
  const [last, setLast] = useSearchParam<string>('temporal.last', temporalDefaults.last)
  const { rank, loss, starts, budget } = requested
  const o: TimingSettings = { first, last, months, history, gap, rank, loss, starts, budget }
  const preview: TimingSettings = { ...o, starts: '1', budget: '600' }
  const loaded = useLoaded(String(revision), async () => {
    const { plan, input, batches } = await readStudies(run!, excluded)
    const dates = plan.splits.flatMap(s => [...s.train, ...s.test].map(r => monthNumber(r.date.slice(0, 7))))
    const lo = Math.min(...dates), hi = Math.max(...dates)
    const choices = Array.from({ length: hi - lo + 1 }, (_, i) => month(lo + i))
    const archives = run!.archive ? await unpackWindows(run!.archive, plan, run!.grid, input, batches) : null
    return { plan, input, batches, archives, choices: [...new Set([...choices, temporalDefaults.first, temporalDefaults.last])].sort() }
  })
  const active = useRef<AbortController | null>(null)
  const pickFile = useRef<HTMLInputElement>(null)
  const [message, setMessage] = useState(''), [problem, setProblem] = useState('')
  useEffect(() => () => active.current?.abort(), [])
  const stored = useMemo(() => {
    if (!loaded.data) return null
    const { batches, archives, plan } = loaded.data
    const study = batches.map(t => preset(t, o)).find(Boolean)
    const archive = study && archives?.get(study.digest)
    return { study, profiles: study && archive ? sliceWindows(archive, study, plan, run!.grid) : undefined }
  }, [loaded.data, first, last, months, history, gap, rank, loss, starts, budget, run])
  if (!loaded.data) return <Empty>{loaded.error || 'Checking the calendar and private results…'}</Empty>
  const { plan, input, batches, choices } = loaded.data
  const match = (t: Temporal) => (Object.keys(o) as (keyof TimingSettings)[]).every(k => t.options[k] === o[k])
  const shown = temporalRun && match(temporalRun) ? temporalRun : stored?.study ?? temporalRun ?? batches[0]
  const profiles = temporalRun && shown === temporalRun ? temporalRun.profiles : stored?.profiles ?? loaded.data.archives?.get(shown?.digest)
  const save = async () => {
    if (!profiles || !shown) return
    setProblem('')
    try {
      const blob = await encodeProfiles(profiles)
      downloadBlob(blob, 'PMF-' + shown.options.months + 'mo-' + shown.digest.slice(0, 12) + '.pmfprofiles')
    } catch { setProblem('Unable to save profiles. Try a shorter study.') }
  }
  const start = async (file?: File, options: TimingSettings = o) => {
    active.current?.abort()
    const work = new AbortController()
    active.current = work
    setProblem('')
    try {
      const pairs = batches[0]?.pairs ?? nearby(plan.splits.map(s => s.site), names)
      const result = await runTemporal(plan, input, pairs, options, work.signal, setMessage, run!.grid, file)
      if (work.signal.aborted) return
      if (file) {
        const settings = result.options
        setFirst(settings.first); setLast(settings.last); setMonths(settings.months)
        setGap(settings.gap); setHistory(settings.history); restore(settings)
      }
      setTemporalRun(result)
    } catch (e) {
      if (!work.signal.aborted) setProblem(e instanceof Error ? e.message : 'Unable to validate.')
    } finally {
      if (!work.signal.aborted) setMessage('')
    }
  }
  return <>
    <div className="frame-controls"><RefitPanel>
      {fitControls}
      <Select label="First test" options={choices} value={first} onChange={setFirst} />
      <Select label="Through" options={choices} value={last} onChange={setLast} />
      <Segmented label="Test months" options={durations} value={months} onChange={setMonths} />
      <Segmented label="Training months" options={histories} value={history} onChange={setHistory} />
      <Segmented label="Skip months" options={gaps} value={gap} onChange={setGap} />
      <button className="btn primary" disabled={!!message || index.loading || (!batches.length && !!index.error)} onClick={() => start()}>Run time windows</button>
      <input ref={pickFile} type="file" hidden aria-label="Window profiles file" accept=".pmfprofiles" onChange={e => {
        const file = e.target.files?.[0]
        e.target.value = ''
        if (file) void start(file)
      }} />
      <button className="btn" disabled={!!message || (!batches.length && !names.size)} onClick={() => pickFile.current?.click()}>Open window profiles</button>
      {profiles && <button className="btn" disabled={!!message} onClick={save}>Save window profiles</button>}
    </RefitPanel>
      {message && <button className="btn" onClick={() => { active.current?.abort(); setMessage('') }}>Cancel validation</button>}
      <span className="frame-readout">{shown && shown === temporalRun ?
        (temporalRun.profiles.fits.length - temporalRun.failures) + ' fitted libraries in memory · Save before replacing or unloading' :
        profiles ? profiles.fits.length + ' bundled libraries · Ready to compare' :
        'Saved summaries · Run or open profiles to access fitted libraries'}</span>
      <ChartGuide trigger="Windows and saved profiles" heading="Time windows and saved profiles">
        <p>All sites train before the same cutoff and test the next block of months. The last window ends at the selected month. Custom fits run locally and can take several minutes. Keep this page open while fitting.</p>
        <p>Bundled libraries open automatically when available. Save window profiles downloads all individual and pooled fits for that calendar, including the grid, settings, training IDs and diagnostics. Keep this file private. Opening it with the matching PMF file recomputes scores without training.</p>
      </ChartGuide>
    </div>
    {message && <p role="status" className="chart-note">{message}</p>}
    {(problem || index.error) && <p role="alert" className="chart-note">{problem || index.error}</p>}
    {shown && !match(shown) && <p className="chart-note"><strong>Pending settings.</strong> Run time windows under Refit to apply them. The results below use the settings shown.</p>}
    {shown ? <Results profiles={profiles} meta={meta} data={shown} saved={batches} name={name} height={height} /> : !message && <Empty>
      <p>Every window trains each site and each pair of neighbours again, on earlier filters only.</p>
      <div className="frame-controls">
        <button className="btn primary" disabled={index.loading || !!index.error} onClick={() => start()}>Run time windows</button>
        <button className="btn" disabled={index.loading || !!index.error} onClick={() => { restore(preview); void start(undefined, preview) }}>Quick preview</button>
      </div>
      <p>The full 3-month calendar is a few hundred fits, 15 to 20 minutes on a recent laptop. The preview uses one start and 600 sweeps, about two minutes. Read its errors and gaps, not its pair decisions, which need finished fits. Under Refit, a later first test shortens both.</p>
    </Empty>}
  </>
}
