import { createContext, useContext, type ReactNode } from 'react'
import type { Experiment, ExperimentStep } from '@/lib/experiments'
import type { HistoryRecord } from '@/lib/investigationHistory'
import { sharesPage } from '@/lib/experimentIndex'
import { useHeaderNav } from '@/lib/headerNav'
import { patchHash, useSearchParam } from '@/lib/url'

const Context = createContext<{
  studies: Experiment[]
  key: string
  active?: Experiment
  end: () => void
  visit: (step: ExperimentStep) => void
  back: () => void
} | null>(null)

export function ExperimentProvider({ studies, children }: { studies: Experiment[]; children: ReactNode }) {
  const nav = useHeaderNav()
  const [key] = useSearchParam<string>('investigations.experiment', '')
  const end = () => patchHash({}, { 'investigations.experiment': null, 'investigations.date': null })
  const active = studies.find(s => s.key === key)
  const visit = (step: ExperimentStep) => {
    if (step.query) patchHash({}, step.query)
    nav?.goTo(step)
  }
  const back = () => {
    patchHash({}, { 'investigations.view': 'experiments' })
    nav?.goTo({ tab: 'investigations' })
    window.scrollTo(0, 0)
  }
  return <Context.Provider value={{ studies, key, active, end, visit, back }}>{children}</Context.Provider>
}

export const useExperimentGuide = () => useContext(Context)

/** A meeting opened from the chronology can be outside the guide's figure list. */
export function ExperimentReturn({ tab, page, record }: { tab: string; page?: string; record?: HistoryRecord }) {
  const context = useExperimentGuide()
  const [date] = useSearchParam<string>('investigations.date', '')
  if (!context?.key) return null
  const update = context.active?.updates?.find(item => item.date === date && item.meeting === page && tab === 'meeting')
  const study = record?.id === context.key && record.charts.some(c => c.tab === tab && c.page === page)
  if (!update && !study) return null
  return <div className="experiment-links" data-export="skip">
    <button type="button" className="area-card-link" onClick={context.back}>← Experiments</button>
    <strong>{update?.title ?? record?.title}</strong>
  </div>
}

export function RecordExperiments({ record }: { record: HistoryRecord }) {
  const context = useExperimentGuide()
  const guides = context?.studies.filter(s => sharesPage(s, record))
  if (!guides?.length) return null
  const open = (key: string) => {
    patchHash({}, { 'investigations.view': 'experiments', 'investigations.experiment': key, 'investigations.date': null })
    window.scrollTo(0, 0)
  }
  return <div className="experiment-related"><h4>Experiments using these pages</h4>
    {guides.map(g => <button key={g.key} className="area-card-link" type="button" onClick={() => open(g.key)}>{g.question} →</button>)}
  </div>
}

/** Only the charts in the chosen investigation carry links. Dashboard tiles and exports stay clear. */
export function ExperimentLinks({ id }: { id: string }) {
  const context = useContext(Context)
  const item = context?.active
  if (!context || !item) return null
  const position = item.steps.findIndex(step => step.id === id)
  if (position < 0) return null
  return <nav className="experiment-links" data-export="skip" aria-label={item.question}>
    <div className="experiment-answer"><strong>{item.question}</strong> {item.finding}</div>
    <button className="area-card-link" type="button" onClick={context.back}>← Experiments</button>
    {item.steps.map((s, i) => s.id === id ? <strong key={s.id} aria-current="step">{i + 1} · {s.label}</strong> :
      <button key={s.id} type="button" className="area-card-link" data-neighbor={Math.abs(position - i) === 1} onClick={() => context.visit(s)}>{i + 1} · {s.label}</button>)}
    <button type="button" className="area-card-link" onClick={context.end}>End guide</button>
  </nav>
}
