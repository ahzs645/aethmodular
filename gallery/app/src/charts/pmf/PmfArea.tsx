import { createContext, useContext, useEffect, useRef } from 'react'
import { ChartGuide } from '@/components/ChartGuide'
import { Empty } from '@/components/ChartFrame'
import { MoreControls, Segmented, Select, Toggle } from '@/components/Controls'
import { ScrubField } from '@/components/ScrubField'
import { useFixedPmf } from '@/lib/fixedPmfSession'
import { pct } from '@/lib/format'
import { budgets, losses, ranks, starts } from '@/lib/sitePmf'
import { useSearchParam } from '@/lib/url'

/** true on the PMF page, whose bar draws the file, weights and limit once; a Dashboard tile draws its own */
export const PmfAreaContext = createContext(false)

export const views = ['questions', 'archive', 'replication', 'fixed', 'network', 'filters', 'reading', 'smoke'] as const
export type PmfView = typeof views[number]
const viewNames: Record<PmfView, string> = { questions: 'Questions', archive: 'Addis archive',
  replication: 'Published PMF vs Recreated PMF', fixed: 'Fixed profiles', network: 'Network heatmap', filters: 'Every filter', reading: 'Read a spectrum', smoke: 'Wood smoke' }

/** How the four sets of Addis amounts are named on every view (the definitions are in PmfTerms). */
export const terms = { published: 'Published', recreated: 'Recreated', recovered: 'Recovered', fixed: 'Recreated, fixed' } as const

export function PmfTerms() {
  return <ChartGuide trigger="What do the names mean?" heading="Names used for the PMF results">
    <p><strong>Published</strong> · The amounts in the 2023 Addis archive, as the paper reports them.</p>
    <p><strong>Recreated</strong> · Our refit of the same filters. Shapes and amounts are estimated together, and the run closest to the published amounts is kept.</p>
    <p><strong>Recovered</strong> · Shapes solved back from the published amounts and the measured spectra. This is the library used in Fixed profiles and for new filters.</p>
    <p><strong>Fixed</strong> · A library’s shapes are held as they are and only the amounts are fitted. Recovered amounts are always fixed fits. “Recreated, fixed” applies the recreated shapes the same way.</p>
    <p><strong>Blank weights</strong> · Which field blanks set the noise at each wavenumber. Reference uses the blanks assumed for the recovered library. Closest match uses the 12 blanks (set 43,989 of 50,388) whose refit came nearest to the published amounts. The original list is unknown.</p>
  </ChartGuide>
}

/** Use the public scans, or open, add, switch and unload private files. One source is loaded at a time. */
export function FileControl() {
  const { run, load, unload, close, bundles, choose, index, isPublic, openPublic, sourceName } = useFixedPmf()
  const ref = useRef<HTMLInputElement>(null)
  return <>
    {bundles.length > 1 && <Select label="Active file" options={bundles} value={bundles[index]} onChange={v => choose(bundles.indexOf(v))} />}
    <input ref={ref} type="file" accept=".pmf" hidden aria-label="Private PMF bundle" onChange={e => {
      const file = e.target.files?.[0]
      if (file) load(file, !!run && !isPublic)
      e.target.value = ''
    }} />
    {isPublic && <span className="frame-readout" title="Computed in this browser from the scans and amounts this gallery publishes">{sourceName}</span>}
    {!bundles.length && <button className="btn" onClick={() => openPublic('public')}>Use public Addis scans</button>}
    <button className="btn" onClick={() => ref.current?.click()}>{run && !isPublic ? 'Add file' : 'Open PMF file'}</button>
    {!!bundles.length && <button className="btn quiet" onClick={unload}>Unload</button>}
    {bundles.length > 1 && <button className="btn quiet" onClick={close}>Unload all</button>}
  </>
}

/** What a view about several sites shows while only Addis, or nothing, is open. */
export function NeedsSites() {
  const { addisOnly, openPublic } = useFixedPmf()
  return <Empty>
    <p>{addisOnly ? 'Only the Addis Ababa scans are open. ' : ''}This view compares sites. Load every site’s public scans, or open a private .pmf file.</p>
    <button className="btn primary" onClick={() => openPublic('sites')}>Load all sites</button>
    <p>About 15 MB. The scans are prepared in this browser, usually within seconds.</p>
  </Empty>
}

/** The blank weighting of every fixed fit, and the residual limit that flags a filter for review. */
export function WeightControls() {
  const { run, modes, weight, setWeight, rule, setRule, percent, setCustom, limit, follow } = useFixedPmf()
  if (!run) return null
  const linked = rule === 'Own limit'
  return <>
    <Segmented label="Blank weights" value={weight} options={modes} onChange={setWeight}
      optionLabel={v => v === 'Alternative' ? run.alternative : v} />
    {linked ? <span className="frame-readout">Review limit · {pct(limit, 2)}</span> :
      <Segmented label="Review limit" value={rule} options={['Reference', 'Alternative', 'Custom'] as const} onChange={setRule}
        title="Flags only. The fitted amounts stay the same."
        optionLabel={v => v === 'Custom' ? v : (v === 'Reference' ? v : run.alternative) + ' ' + pct(run.weights[Number(v === 'Alternative')].limit, 2)} />}
    {rule === 'Custom' && <ScrubField label="Residual limit" unit="%" min={0} max={100} step={0.1}
      value={percent} onChange={v => setCustom(String(v))} />}
    <Toggle label="Follow weights" checked={linked} title="Use the cutoff calibrated for the selected weighting" onChange={follow} />
  </>
}

/** What a chart outside the PMF page needs of its own: nothing on the page itself. */
export function TileSettings({ weights = true }: { weights?: boolean }) {
  return useContext(PmfAreaContext) ? null : <>{weights && <WeightControls />}<FileControl /></>
}

/** The views that read their own published tables and need no PMF file. */
const standalone: readonly PmfView[] = ['archive', 'filters', 'reading', 'smoke']

export function PmfBar({ view, onView }: { view: PmfView; onView: (v: PmfView) => void }) {
  const { run, ensure } = useFixedPmf()
  useEffect(() => { if (!standalone.includes(view)) ensure() }, [view, ensure])
  return <div className="pmf-bar">
    <div className="frame-controls">
      <Segmented label="PMF" value={view} options={views} onChange={onView} optionLabel={v => viewNames[v]} />
      <PmfTerms />
    </div>
    {!standalone.includes(view) && <div className="frame-controls">
      <FileControl />
      {run && <WeightControls />}
    </div>}
  </div>
}

type Fit = { rank: typeof ranks[number]; loss: typeof losses[number]; starts: typeof starts[number]; budget: typeof budgets[number] }

/** The settings every refit has, under a chart's own keys and defaults. */
export function useFitSettings(prefix: string, base: Fit) {
  const [rank, setRank] = useSearchParam<Fit['rank']>(prefix + '.rank', base.rank, ranks)
  const [loss, setLoss] = useSearchParam<Fit['loss']>(prefix + '.loss', base.loss, losses)
  const [count, setCount] = useSearchParam<Fit['starts']>(prefix + '.starts', base.starts, starts)
  const [budget, setBudget] = useSearchParam<Fit['budget']>(prefix + '.budget', base.budget, budgets)
  return {
    fit: { rank, loss, starts: count, budget } as Fit,
    restore: (o: Fit) => { setRank(o.rank); setLoss(o.loss); setCount(o.starts); setBudget(o.budget) },
    controls: <>
      <Segmented label="Factors" options={ranks} value={rank} onChange={setRank} />
      <Segmented label="Loss" options={losses} value={loss} onChange={setLoss} />
      <Segmented label="Starts" options={starts} value={count} onChange={setCount} />
      <Segmented label="Sweep cap" options={budgets} value={budget} onChange={setBudget} />
    </>,
  }
}

export const describeFit = (o: Fit) => o.rank + ' factors · ' + o.loss + ' · ' + o.starts + ' start' + (o.starts === '1' ? '' : 's') + ' · up to ' + o.budget + ' sweeps'

/** Everything that would train new shapes, folded away: opening a saved result needs none of it. */
export function RefitPanel({ children }: { children: React.ReactNode }) {
  return <MoreControls label="Refit">{children}</MoreControls>
}
