import { MeetingFigureLink } from '@/components/MeetingFigureLink'
import { EVIDENCE_LABELS, type InvestigationHistory } from '@/lib/investigationHistory'
import { QUESTIONS, QUESTION_LINKS, RESEARCH_CHECKS, RESEARCH_QUESTION, type QuestionId } from '@/lib/researchQuestions'
import { useSearchParam } from '@/lib/url'
import { meetingFigures } from '@/meetings'
import type { Section } from '@/sections/types'

// Positions stay fixed as the reader follows a link. The topology comes from shared figures.
const positions: Record<QuestionId, [number, number]> = {
  calibration: [33, 14], baseline: [76, 16], optics: [75, 51],
  mac: [68, 83], reference: [22, 81], season: [23, 46],
}
const questionIds = QUESTIONS.map(q => q.id)

export function ResearchQuestionMap({ history, questionRecords, onRecord }: {
  history?: InvestigationHistory; questionRecords?: Section['questionRecords']; onRecord: (id: string) => void
}) {
  const [id, setId] = useSearchParam<QuestionId>('investigations.question', 'calibration', questionIds)
  const question = QUESTIONS.find(q => q.id === id)!
  const checks = RESEARCH_CHECKS.filter(c => c.questions.includes(id))
  const sources = (questionRecords?.[id] ?? []).flatMap(key => history?.records.filter(r => r.id === key) ?? [])
  return <section aria-label="Research concept map" className="question-workspace">
    <section className="panel question-overview">
      <h3>Research question</h3>
      <p className="question-main">{RESEARCH_QUESTION}</p>
      <div className="concept-network" role="group" aria-label="Choose a research concept">
        <svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">
          {QUESTION_LINKS.map(({ a, b }) => <line key={a + b}
            x1={positions[a][0]} y1={positions[a][1]} x2={positions[b][0]} y2={positions[b][1]}
            className={a === id || b === id ? 'active' : undefined} />)}
        </svg>
        {QUESTIONS.map(q => <button key={q.id} type="button" className="concept-node"
          aria-pressed={q.id === id} onClick={() => setId(q.id)}
          style={{ left: positions[q.id][0] + '%', top: positions[q.id][1] + '%' }}>
          <span className={'concept-dot' + (q.id === 'reference' ? ' open' : '')} aria-hidden="true" />
          <span className="concept-label">{q.label}</span>
        </button>)}
      </div>
      <p className="question-legend">Select a concept to see its tests. A line connects questions that share a figure. The hollow node marks the open Addis validation question.</p>
    </section>
    <section className="panel question-detail" aria-label="Selected research question">
      <div className="history-list-heading"><h3>{question.label}</h3><span className="history-badge">{question.status}</span></div>
      <h4>{question.question}</h4>
      <p>{question.finding}</p>
      <div className="question-limit"><strong>What remains uncertain</strong><p>{question.limit}</p></div>
      <h5>Tests and figures</h5>
      <ul className="question-tests">{checks.map(check => {
        const { meeting } = meetingFigures.get(check.figure)!
        return <li key={check.figure}>
          <MeetingFigureLink id={check.figure}>{check.label}</MeetingFigureLink>
          <time dateTime={meeting.date} title="Gallery meeting">{meeting.label}</time>
          {check.questions.length > 1 && <div className="question-related">Also addresses {check.questions.filter(q => q !== id).map(q =>
            <button key={q} className="area-card-link" type="button" onClick={() => setId(q)}>{QUESTIONS.find(item => item.id === q)!.label}</button>)}</div>}
        </li>
      })}</ul>
      {sources.length > 0 && <details className="question-sources"><summary>Research records ({sources.length})</summary>
        <ul>{sources.map(r => <li key={r.id}><button type="button" className="area-card-link" onClick={() => onRecord(r.id)}>{r.title}</button>
          <small>{EVIDENCE_LABELS[r.evidence]}</small></li>)}</ul>
      </details>}
    </section>
  </section>
}
