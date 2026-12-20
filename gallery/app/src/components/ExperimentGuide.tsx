import { createContext, useContext, useEffect, useState, type ReactNode } from 'react'
import type { Experiment, ExperimentStep } from '@/lib/experiments'
import type { HistoryRecord } from '@/lib/investigationHistory'
import { sharesPage } from '@/lib/experimentIndex'
import { findChart, useHeaderNav } from '@/lib/headerNav'
import { patchHash, useSearchParam } from '@/lib/url'

const Context = createContext<{
  studies: Experiment[]
  key: string
  guide?: { id: string; question: string; note?: string; study?: Experiment }
  end: () => void
  visit: (step: ExperimentStep) => void
  back: () => void
} | null>(null)

export function ExperimentProvider({ studies, tab, page, record, children }: {
  studies: Experiment[]; tab: string; page?: string; record?: HistoryRecord; children: ReactNode
}) {
  const nav = useHeaderNav()
  const [key] = useSearchParam<string>('investigations.experiment', '')
  const end = () => patchHash({}, { 'investigations.experiment': null, 'investigations.date': null })
  const [date] = useSearchParam<string>('investigations.date', '')
  const active = studies.find(s => s.key === key)
  // A linked meeting may have no steps of its own. Keep the return path there, too.
  const update = active?.updates?.find(u => u.date === date && tab === 'meeting' && u.meeting === page)
  const hasStep = active?.steps.some(s => s.tab === tab && (s.meeting ?? s.page) === page)
  const isRecord = record?.id === key && record.charts.some(c => c.tab === tab && c.page === page)
  const id = [key, tab, page].join('/')
  const guide = active && (hasStep || update)
    ? { id, question: active.question, note: update?.title, study: active }
    : isRecord ? { id, question: record.title, note: record.question } : undefined
  const visit = (step: ExperimentStep) => {
    if (step.query) patchHash({}, step.query)
    nav?.goTo(step)
  }
  const back = () => {
    patchHash({}, { 'investigations.view': 'experiments' })
    nav?.goTo({ tab: 'investigations' })
    window.scrollTo(0, 0)
  }
  return <Context.Provider value={{ studies, key, guide, end, visit, back }}>{children}</Context.Provider>
}

export const useExperimentGuide = () => useContext(Context)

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

export function ExperimentSteps({ study, current, visit }: {
  study: Experiment; current?: string; visit: (step: ExperimentStep) => void
}) {
  return <ol className="experiment-steps">{study.steps.map((step, i) => <li key={step.id}>
    <button className="btn" type="button" aria-current={step.id === current ? 'step' : undefined} onClick={() => visit(step)}>
      <span>{i + 1}</span>{step.label} <span aria-hidden="true">→</span>
    </button>
  </li>)}</ol>
}

/** Only mounted while the guide is open. The most visible step can change as the reader scrolls. */
export function ExperimentPanel({ close }: { close: () => void }) {
  const context = useExperimentGuide()
  const guide = context?.guide
  const study = guide?.study
  const [current, setCurrent] = useState<string>()
  useEffect(() => {
    if (!study) return
    const track = () => {
      const top = document.querySelector('.app-header')?.getBoundingClientRect().bottom ?? 0
      let best = 0, visible: string | undefined
      for (const step of study.steps) {
        const box = findChart(step)?.getBoundingClientRect()
        if (!box) continue
        const height = Math.min(box.bottom, window.innerHeight) - Math.max(box.top, top)
        if (height > best) { visible = step.id; best = height }
      }
      setCurrent(visible)
    }
    track()
    window.addEventListener('scroll', track)
    window.addEventListener('resize', track)
    return () => { window.removeEventListener('scroll', track); window.removeEventListener('resize', track) }
  }, [study])
  if (!guide || !context) return null
  return <nav className="experiment-panel" aria-label="Experiment guide" data-export="skip">
    <button type="button" className="area-card-link" onClick={() => { close(); context.back() }}>← Experiments</button>
    <h3>{guide.question}</h3>
    {guide.note && <p className="subtitle">{guide.note}</p>}
    {study && <>
      <ExperimentSteps study={study} current={current} visit={step => { close(); context.visit(step) }} />
      <h4>What we found</h4>
      <p>{study.finding}</p>
    </>}
    <button className="area-card-link" type="button" onClick={() => { close(); context.end() }}>End guide</button>
  </nav>
}
