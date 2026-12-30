import { useEffect, useMemo, type ReactNode } from 'react'
import { ChartFrame } from '@/components/ChartFrame'
import { addisProjections, compareMass, readReplay } from '@/lib/addisReplay'
import { useLoaded } from '@/lib/data'
import { baseFilterId } from '@/lib/filterId'
import { within } from '@/lib/fixedPmf'
import { useFixedPmf } from '@/lib/fixedPmfSession'
import { fmt, pct } from '@/lib/format'
import { useHighlightActions } from '@/lib/highlight'
import { summarize } from '@/lib/networkPmf'
import { useNetworkRun } from '@/lib/networkSession'
import { usePmfSites } from '@/lib/pmfSites'
import { repeats, siteCounts, sitesHolding } from '@/lib/pmfCount'
import { published, splitRows } from '@/lib/pmfSplit'
import { assessPair } from '@/lib/temporalPmf'
import { readStudies } from '@/lib/temporalStudies'
import { patchHash } from '@/lib/url'
import { useAllowedGap } from './PairCard'
import type { PmfView } from './PmfArea'

type Row = { key: string; question: string; answer: ReactNode; detail: ReactNode; action: string; go: () => void; ready: boolean }

/** Opens a view with its settings in place; null puts a setting back to its default. */
const show = (view: PmfView, query: Record<string, string | null> = {}) => patchHash({}, { 'pmf.view': view, ...query })

/** The nine questions people bring to the PMF study, each answered from the scans or file in use, with the view that shows it. */
export function PmfQuestions({ onFilter }: { onFilter: (id: string) => void }) {
  const { run, loading, error, mode, limit, revision, progress, refitting, refitError, askRefit, isPublic, addisOnly } = useFixedPmf()
  useEffect(askRefit, [askRefit])
  const { pinnedId } = useHighlightActions()
  const { name } = usePmfSites()
  const [gap] = useAllowedGap()
  const network = useNetworkRun(true)
  const replay = useMemo(() => {
    if (!run?.replay) return null
    try {
      const data = readReplay(run), winner = data.fits[0]
      const rows = addisProjections(run, data, winner, mode)
      const matched = rows.filter(r => r.archived), later = rows.filter(r => !r.archived)
      return { rows, later, mass: compareMass(matched.map(r => r.archived!), matched.map(r => r.joint!)), matched: matched.length }
    } catch { return null }
  }, [run, mode])
  const studies = useLoaded(revision + ':' + !!network.excluded, async () =>
    run?.temporal?.length && network.excluded ? (await readStudies(run, network.excluded)).batches : null)
  const quarterly = studies.data?.find(t => t.options.months === '3') ?? studies.data?.[0]
  const pairs = useMemo(() => quarterly?.pairs.map((_, k) => assessPair(quarterly, k, Number(gap) / 100, 3))
    .sort((a, b) => b.support - a.support), [quarterly, gap])
  const candidates = pairs?.filter(p => p.label === 'Candidate')
  const transfers = useMemo(() => {
    if (!network.experiment) return null
    const { results } = network.experiment
    const gaps = results.flatMap((_, r) => results.flatMap((_, c) => r === c ? [] : [summarize(results, r, c, mode, limit)?.delta ?? null]))
    const known = gaps.filter(v => v !== null)
    return { n: known.length, worse: known.filter(v => v > 0).length }
  }, [network.experiment, mode, limit])

  const pinned = pinnedId && run?.byId.get(baseFilterId(pinnedId))
  const latest = replay?.later[replay.later.length - 1]
  const filter = pinned ? { id: baseFilterId(pinnedId!), fit: pinned.fits[mode], date: pinned.date, why: 'The pinned filter' }
    : latest && run ? { id: latest.id, fit: run.byId.get(latest.id)!.fits[mode], date: latest.date, why: 'The latest Addis filter' } : null
  const laterOk = replay && run ? replay.later.filter(r => within(run.byId.get(r.id)!.fits[mode], limit)).length : 0
  const wait = loading ? progress || 'Loading the study…' : !run ? 'Needs the Addis scans' : null
  const absent = refitting ? 'Refitting in this browser…' : refitError || 'This file has no saved result for it'
  // The two questions about other sites need every site's scans, then libraries that only a study file brings ready made.
  const others = !run || addisOnly ? 'Needs all sites' : wait
  const unfitted = (what: string) => isPublic ? what : absent
  const changedLater = replay?.later.filter(r => r.changed).length ?? 0, changedAll = replay?.rows.filter(r => r.changed).length ?? 0
  const { 4: four, 5: five } = repeats.Blanks.AIRSpec, atFour = sitesHolding(4), atFive = sitesHolding(5)
  const same = splitRows.find(r => r.key === 'shapes')!, all = splitRows.find(r => r.key === 'all')!

  const rows: Row[] = [
    { key: 'paper', question: 'Can we reproduce the paper?', ready: !!replay,
      answer: replay ? 'Closely, within ' + pct(replay.mass.misfit, 1) + ' misfit' : wait ?? absent,
      detail: replay ? replay.mass.same + ' of ' + replay.matched + ' filters keep their leading factor. The published amounts helped choose this fit.' : 'Compares our refit with the 2023 archive, filter by filter.',
      action: 'Compare with the paper', go: () => show('replication', { 'replay.view': null, 'replay.fit': null }) },
    { key: 'split', question: 'Is the wood and charcoal split settled?', ready: true,
      answer: 'No, though the sum moves less',
      detail: 'Wood is ' + fmt(same.wood.lo, 1) + ' to ' + fmt(same.wood.hi, 1) + ' % across blank sets that give the same five shapes, and ' + fmt(all.wood.lo, 1) + ' to ' +
        fmt(all.wood.hi, 1) + ' % across all of them. The paper has ' + fmt(published.wood, 1) + ' %. The choice of baseline moves it too.',
      action: 'See the split', go: () => show('replication', { 'replay.view': 'Blank sets' }) },
    { key: 'smoke', question: 'What are the Wood Burning and Charcoal factors?', ready: true,
      answer: 'At Addis, Charcoal is probably fresh wood smoke',
      detail: 'See every spectrum side by side, a map of similar filters, the soot of each day and what goes with each factor. What Wood Burning stands for is still open.',
      action: 'See every filter', go: () => show('filters') },
    { key: 'reading', question: 'What do the factor names stand for in the spectrum?', ready: true,
      answer: 'Fossil Fuel Combustion is mostly ammonium sulfate, and Sea Salt Mixed mostly dust',
      detail: 'Measured sulfate, dust, potassium and black carbon split every spectrum and every factor into parts. The same work found gypsum on most dry-season filters.',
      action: 'Read a spectrum', go: () => show('reading') },
    { key: 'count', question: 'How many factors can we trust?', ready: true,
      answer: 'Four at Addis, fewer at most sites',
      detail: 'All four come back in ' + four + ' % of random half splits and all five in ' + five + ' %, mainly because the split between wood and charcoal changes. Of ' + siteCounts.length + ' sites tested, four hold at ' + atFour + ' and five at ' + (atFive || 'none') + '.',
      action: 'See the factor count', go: () => show('replication', { 'replay.view': 'Factor count' }) },
    { key: 'later', question: 'What changed on later filters?', ready: !!replay,
      answer: replay ? changedLater + ' of ' + replay.later.length + ' get a different leading factor' : wait ?? absent,
      detail: replay ? 'Our two libraries disagree on ' + changedAll + ' of all ' + replay.rows.length + ' Addis filters. ' + laterOk + ' of the ' + replay.later.length + ' later filters are within the review limit.'
        : 'Applies both libraries to Addis filters the paper did not have.',
      action: 'List the changed filters', go: () => show('replication', { 'replay.view': 'Changed filters', 'replay.group': 'Additional', 'replay.changed': null }) },
    { key: 'filter', question: 'Does this new filter fit?', ready: !!filter,
      answer: filter ? (within(filter.fit, limit) ? 'Yes, ' : 'Review it: ') + filter.id + ' leaves ' + pct(filter.fit.residual, 1) + ' unexplained' : wait ?? absent,
      detail: filter ? filter.why + ', ' + filter.date + '. The review limit is ' + pct(limit, 2) + '. Pin another filter to check that one.' : 'Scores one filter against the five recovered Addis shapes.',
      action: 'Check the filter', // the pin is set last: opening the view re-reads the address, which still has the old one
      go: () => { show('fixed', { 'fixed.view': 'Reconstruction' }); if (filter) onFilter(filter.id) } },
    { key: 'library', question: 'Which site library should I use?', ready: !!transfers,
      answer: transfers ? 'Usually the site’s own' : others ?? (network.status || network.failure || (run?.networkModel ? 'Scoring the bundled libraries…' : unfitted('Fit the site libraries first'))),
      detail: transfers ? 'Another site’s library had the higher error in ' + transfers.worse + ' of ' + transfers.n + ' transfers.' : 'Tests every site’s library on every other site’s later filters.',
      action: 'Compare site libraries', go: () => show('network', { 'networkpmf.mode': null, 'networkpmf.metric': 'Gap to local' }) },
    { key: 'pool', question: 'Is pooling worth a trial?', ready: !!candidates,
      answer: candidates ? candidates.length ? 'For ' + candidates.length + ' of ' + pairs!.length + ' nearby pairs' : 'Not for any nearby pair yet'
        : others ?? (studies.error || null) ?? (studies.loading || (run?.temporal?.length && network.loading) ? 'Checking the saved windows…' : unfitted('Run the time windows first')),
      detail: candidates?.length ? candidates.map(p => name(quarterly!.sites[p.a]) + ' and ' + name(quarterly!.sites[p.b]) + ' (' + p.support + ' of ' + p.windows + ' windows)').join(', ') + '.'
        : 'Checks nearby pairs over repeated time windows.',
      action: 'See the pair', go: () => show('network', { 'networkpmf.mode': 'Repeated', 'networkpmf.metric': 'Gap to local',
        ...(candidates?.[0] ? { 'networkpmf.source': quarterly!.sites[candidates[0].a], 'networkpmf.target': quarterly!.sites[candidates[0].b] } : {}) }) },
  ]
  return <ChartFrame id="pmfquestions" title="What the PMF study says" exportable={false}
    subtitle="Current answers, each with the view that shows it.">
    {!run && !loading && <p className="chart-note">{error ? error + ' ' : ''}Choose <strong>Use public Addis scans</strong> above to answer the Addis questions in this browser, or <strong>Open PMF file</strong> to answer all nine from a private study.</p>}
    {isPublic && run && <p className="chart-note">The Addis answers are computed in this browser from the public scans. {addisOnly ? 'The two about other sites need every site’s scans, which Compare site libraries loads.' : 'The two about other sites need libraries, which their views fit here.'} A private study file brings both ready made.</p>}
    <ul className="pmf-questions">{rows.map(r => <li key={r.key} data-question={r.key}>
      <h3>{r.question}</h3>
      <div><strong data-ready={r.ready}>{r.answer}</strong><p>{r.detail}</p></div>
      <button className="btn" onClick={r.go}>{r.action}</button>
    </li>)}</ul>
    <div className="frame-controls">
      <button className="btn quiet" onClick={() => patchHash({}, { 'pmf.view': null })}>Open the published 2023 archive</button>
    </div>
  </ChartFrame>
}
