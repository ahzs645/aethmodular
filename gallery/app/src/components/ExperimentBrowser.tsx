import { createContext, useContext, useState, type ReactNode } from 'react'
import type { Experiment, ExperimentStep } from '@/lib/experiments'
import { useHeaderNav } from '@/lib/headerNav'
import { patchHash, useSearchParam } from '@/lib/url'

const Context = createContext<{
  studies: Experiment[]
  active?: Experiment
  choose: (key: string) => void
  visit: (step: ExperimentStep) => void
  back: () => void
} | null>(null)

export function ExperimentProvider({ studies, children }: { studies: Experiment[]; children: ReactNode }) {
  const nav = useHeaderNav()
  const [key, choose] = useSearchParam<string>('investigations.experiment', '')
  const active = studies.find(s => s.key === key)
  const visit = (step: ExperimentStep) => {
    if (step.query) patchHash({}, step.query)
    nav?.goTo(step)
  }
  const back = () => {
    patchHash({}, { 'investigations.view': 'experiments' })
    nav?.goTo({ tab: 'investigations' })
  }
  return <Context.Provider value={{ studies, active, choose, visit, back }}>{children}</Context.Provider>
}

export function ExperimentBrowser() {
  const context = useContext(Context)
  const [query, search] = useState('')
  if (!context) return null
  const { studies, active, choose, visit } = context
  const filtered = studies.filter(s => [s.question, s.test, s.topic, s.finding, s.limit, ...s.steps.map(step => step.label)]
    .join(' ').toLowerCase().includes(query.trim().toLowerCase()))
  const selected = active && filtered.includes(active) ? active : filtered[0]
  const topics = Array.from(new Set(filtered.map(s => s.topic)))
  const open = (step: ExperimentStep) => {
    choose(selected.key)
    visit(step)
  }
  return <section className="panel experiment-browser" aria-label="Experiment guide">
    <div className="experiment-index">
      <input type="search" aria-label="Find an experiment" placeholder="Find a question or method" value={query} onChange={e => search(e.target.value)} />
      {selected ? <>
        <select aria-label="Experiment" value={selected.key} onChange={e => choose(e.target.value)}>
          {topics.map(topic => <optgroup key={topic} label={topic}>{filtered.filter(s => s.topic === topic).map(s =>
            <option key={s.key} value={s.key}>{s.question}</option>)}</optgroup>)}
        </select>
        <div className="experiment-questions">{topics.map(topic => <div key={topic}>
          <h4>{topic}</h4>
          {filtered.filter(s => s.topic === topic).map(s => <button key={s.key} type="button" aria-pressed={s === selected}
            onClick={() => choose(s.key)}>{s.question}</button>)}
        </div>)}</div>
      </> : <p role="status">No matching experiments. Try another term.</p>}
    </div>
    {selected && <article className="experiment-detail" aria-live="polite">
      <div className="experiment-kicker">{selected.topic} · {selected.steps.length} figures</div>
      <h3>{selected.question}</h3>
      <h4>What we tested</h4><p>{selected.test}</p>
      <ol className="experiment-steps">{selected.steps.map((step, i) => <li key={step.id}>
        <button className="btn" type="button" onClick={() => open(step)}><span>{i + 1}</span>{step.label} <span aria-hidden="true">→</span></button>
      </li>)}</ol>
      <h4>What we found</h4><p>{selected.finding}</p>
      <h4>What remains uncertain</h4><p>{selected.limit}</p>
    </article>}
  </section>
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
    <button type="button" className="area-card-link" onClick={() => context.choose('')}>End guide</button>
  </nav>
}
