import { useEffect, useState } from 'react'
import { AreaPages, matchingPages, PageSearch, type InvestigationArea } from '@/components/AreaHeader'
import { ExperimentBrowser } from '@/components/ExperimentBrowser'
import { InvestigationHistory } from '@/components/InvestigationHistory'
import { Segmented } from '@/components/Controls'
import { ResearchQuestionMap } from '@/components/ResearchQuestionMap'
import type { Section } from '@/sections/types'
import { patchHash, useSearchParam } from '@/lib/url'
import type { InvestigationHistory as History } from '@/lib/investigationHistory'

export function InvestigationsPage({ studyCount = 0, areas, onOpen, history, questionRecords, canOpen = () => true }: {
  studyCount?: number; areas: readonly InvestigationArea[]; onOpen: (tab: string, page?: string) => void; history?: History; questionRecords?: Section['questionRecords']; canOpen?: (tab: string) => boolean
}) {
  type View = 'timeline' | 'connections' | 'concepts' | 'areas' | 'experiments'
  // The public study contributes one record without connections. Lead with the directory there.
  const hasConnections = !!history?.edges.length
  const views: View[] = hasConnections ? ['timeline', 'connections'] : ['areas']
  if (studyCount) views.splice(1, 0, 'experiments')
  const single = studyCount && !hasConnections && history?.records.length === 1 ? history.records[0] : undefined
  if (history && !hasConnections && !single) views.push('timeline')
  if (canOpen('meeting')) views.push('concepts')
  if (hasConnections) views.push('areas')
  const [requested, setView] = useSearchParam<View>('investigations.view', views[0], single ? [...views, 'timeline'] : views)
  const [recordId] = useSearchParam<string>('investigations.record', '')
  // Canonicalize old public bookmarks without disturbing saved groups or chart settings.
  const legacy = single && (requested === 'timeline' || (requested === 'areas' && recordId === single.id))
  const view = legacy ? 'experiments' : requested
  useEffect(() => {
    if (!legacy || !single) return
    // Parent URL listeners register after child effects on first load.
    let cancelled = false
    queueMicrotask(() => {
      if (cancelled) return
      patchHash({}, {
        'investigations.view': 'experiments', 'investigations.order': 'date',
        'investigations.record': null,
        ...(recordId === single.id ? { 'investigations.experiment': single.id, 'investigations.date': single.sourceDate } : {}),
      })
    })
    return () => { cancelled = true }
  }, [legacy, single, recordId])
  const [query, setQuery] = useState('')
  const viewLabel = (v: View) => v === 'concepts' ? 'Concept map' : v[0].toUpperCase() + v.slice(1)
  const matches = areas.map(area => ({ ...area, pages: matchingPages(area, query) })).filter(a => a.pages.length)
  const count = matches.reduce((sum, a) => sum + a.pages.length, 0)
  const openRecord = (id: string) => patchHash({}, {
    'investigations.view': 'timeline', 'investigations.record': id,
    'investigations.search': null, 'investigations.family': null, 'investigations.evidence': null,
  })
  return (
    <>
      <div className="panel weather-head">
        <div>
          <h2 style={{ margin: 0 }}>Investigations</h2>
          <p className="subtitle" style={{ margin: '4px 0 0' }} role="status">
            {view === 'areas' ? `${count} ${count === 1 ? 'page' : 'pages'} across ${matches.length} ${matches.length === 1 ? 'area' : 'areas'}`
              : view === 'experiments' ? studyCount + ' questions · Dates mark reports, meetings and source updates.'
              : view === 'concepts' ? 'Follow a research question to the figures behind it.'
              : history && `${history.records.length} research ${history.records.length === 1 ? 'record' : 'records'}${hasConnections ? ` · ${history.edges.length} documented connections` : ''}`}
          </p>
        </div>
        {view === 'areas' && <PageSearch label="Find an area, topic or date" value={query} onChange={setQuery} />}
        {views.length > 1 && <div className="investigation-views">
          <Segmented label="View" value={view} onChange={setView} options={views} optionLabel={viewLabel} />
          <select aria-label="Investigations view" value={view} onChange={e => setView(e.target.value as View)}>
            {views.map(v => <option key={v} value={v}>{viewLabel(v)}</option>)}
          </select>
        </div>}
      </div>
      {view === 'experiments' ? <ExperimentBrowser history={history} onOpen={onOpen} onRecord={openRecord} canOpen={canOpen} /> : view === 'concepts' ? <ResearchQuestionMap history={history} questionRecords={questionRecords} onRecord={openRecord} />
        : history && view !== 'areas' ? <InvestigationHistory history={history} view={view} onOpen={onOpen} canOpen={canOpen} /> : <div className="area-cards">
        {!matches.length && <p>No matching pages. Try a different topic or date.</p>}
        {matches.map((a) => (
          <section key={a.tab} className="panel area-card" data-area={a.tab}>
            <button type="button" className="area-card-head" onClick={() => onOpen(a.tab, a.pages[0]?.key)} title={`Open ${a.label}`}>
              <strong>{a.label}</strong>
              <span className="area-card-n">{a.pages.length} {a.pages.length === 1 ? 'page' : 'pages'}</span>
            </button>
            <p className="area-card-about">{a.about}</p>
            <AreaPages pages={a.pages} onPage={key => onOpen(a.tab, key)} />
          </section>
        ))}
      </div>}
    </>
  )
}
