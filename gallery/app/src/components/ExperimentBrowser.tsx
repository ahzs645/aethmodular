import { useEffect, useRef, useState } from 'react'
import { Segmented } from '@/components/Controls'
import { useExperimentGuide } from '@/components/ExperimentGuide'
import { StudyRecord } from '@/components/InvestigationHistory'
import { experimentDate, experimentGroups, sharesPage, type BrowseOrder } from '@/lib/experimentIndex'
import type { ExperimentUpdate } from '@/lib/experiments'
import type { InvestigationHistory } from '@/lib/investigationHistory'
import { patchHash, useSearchParam } from '@/lib/url'

const orders = ['topic', 'date'] as const

export function ExperimentBrowser({ history, onOpen, onRecord, canOpen }: {
  history?: InvestigationHistory
  onOpen: (tab: string, page?: string) => void
  onRecord: (id: string) => void
  canOpen: (tab: string) => boolean
}) {
  const context = useExperimentGuide()
  const [order] = useSearchParam<BrowseOrder>('investigations.order', 'topic', orders)
  const [date] = useSearchParam<string>('investigations.date', '')
  const [query, search] = useState('')
  const list = useRef<HTMLDivElement>(null)
  const record = history?.records.length === 1 && !history.edges.length ? history.records[0] : undefined
  const groups = experimentGroups(context?.studies ?? [], order, query, record)
  const rows = groups.flatMap(g => g.items)
  const chosen = rows.filter(row => row.key === context?.key)
  const selected = chosen.find(row => row.date === date) ?? chosen[0] ?? rows[0]
  const guide = selected?.guide
  const byDate = order === 'date'
  const updates = guide?.updates ?? []
  const selectedDate = selected?.date ?? (guide?.key === context?.key ? date : undefined)
  const report = updates.find(item => item.date === selectedDate) ?? updates[updates.length - 1]
  const records = guide && !record ? history?.records.filter(r => sharesPage(guide, r)) : undefined

  // Keep the chosen report in the scrollable list without moving the whole page.
  useEffect(() => {
    const box = list.current
    const button = box?.querySelector('[aria-pressed=true]')
    if (!box || !button) return
    const frame = box.getBoundingClientRect()
    const item = button.getBoundingClientRect()
    if (item.top < frame.top || item.bottom > frame.bottom) box.scrollTop += item.top - frame.top - 40
  }, [order, selected?.value, query])

  if (!context) return null
  const select = (key: string, when?: string, next = order) => patchHash({}, {
    'investigations.order': next === 'date' ? 'date' : null,
    'investigations.experiment': key,
    'investigations.date': when || null,
  })
  const remember = (next = order) => select(selected?.key ?? context.key, report?.date ?? selected?.date, next)
  const dates = new Set(byDate ? [report?.date] : updates.map(item => item.date))
  const peers = guide ? context.studies.flatMap(other => {
    const shared = other.updates?.filter(item => dates.has(item.date))
    return other !== guide && shared?.length ? [{ other, update: shared[shared.length - 1] }] : []
  }) : []
  const jump = (update: ExperimentUpdate, key = selected.key) => {
    search('')
    select(key, update.date, 'date')
    window.scrollTo(0, 0)
  }
  const meetingLink = (update: ExperimentUpdate) => {
    const meeting = update.meeting
    const label = update.linkLabel ?? 'Open meeting'
    return meeting && canOpen('meeting') && <button type="button" className="area-card-link"
      aria-label={label + ' for ' + experimentDate(update.date)}
      onClick={() => { select(selected.key, update.date); onOpen('meeting', meeting) }}>{label} →</button>
  }

  return <section className="panel experiment-browser" aria-label="Experiment guide">
    <div className="experiment-index">
      <div className="experiment-order">
        <Segmented options={orders} value={order} optionLabel={v => v === 'topic' ? 'By topic' : 'By date'} onChange={remember} />
      </div>
      <input type="search" aria-label="Find an experiment" placeholder="Find a question, method or date" value={query} onChange={e => search(e.target.value)} />
      {selected ? <>
        <select aria-label="Experiment" value={selected.value} onChange={e => {
          const row = rows.find(r => r.value === e.target.value)
          if (row) select(row.key, row.date)
        }}>
          {groups.map(group => <optgroup key={group.label} label={group.label}>{group.items.map(row =>
            <option key={row.value} value={row.value} data-experiment={row.guide?.key}>{row.label}</option>)}</optgroup>)}
        </select>
        <div className="experiment-questions" ref={list}>{groups.map(group => <div key={group.label}>
          <h4>{group.label}</h4>
          {group.items.map(row => <button key={row.value} type="button" aria-pressed={row === selected}
            onClick={() => select(row.key, row.date)}>{row.label}</button>)}
        </div>)}</div>
      </> : <p role="status">No matching experiments. Try another term.</p>}
    </div>
    {selected && <article className="experiment-detail" aria-live="polite">
      {selected.record && <StudyRecord record={selected.record} canOpen={canOpen}
        onOpen={(tab, page) => { remember(); onOpen(tab, page) }} />}
      {guide && <>
        <div className="experiment-kicker">{guide.topic} · {guide.steps.length} {guide.steps.length === 1 ? 'figure' : 'figures'}
          {byDate && ' · ' + experimentDate(report?.date)}</div>
        <h3>{guide.question}</h3>
        {byDate && report && <section className="experiment-report">
          <strong>{report.title}</strong>
          <p>{report.detail}</p>
          {meetingLink(report)}
          {updates.length > 1 && <nav aria-label="Reports for this question">{updates.map(item =>
            <button type="button" key={item.date} className="area-card-link" aria-current={report === item ? 'date' : undefined}
              onClick={() => jump(item)}>{experimentDate(item.date)}</button>)}</nav>}
        </section>}
        <h4>What we tested</h4><p>{guide.test}</p>
        <ol className="experiment-steps">{guide.steps.map((step, i) => <li key={step.id}>
          <button className="btn" type="button" onClick={() => { remember(); context.visit(step) }}>
            <span>{i + 1}</span>{step.label} <span aria-hidden="true">→</span>
          </button>
        </li>)}</ol>
        <h4>What we found</h4><p>{guide.finding}</p>
        <h4>What remains uncertain</h4><p>{guide.limit}</p>
        {!byDate && updates.length > 0 && <>
          <h4>How the question developed</h4>
          <ol className="experiment-updates">{updates.map(item => <li key={item.date}>
            <button className="area-card-link" type="button" onClick={() => jump(item)}>{experimentDate(item.date)}</button>
            <div><strong>{item.title}</strong><p>{item.detail}</p>{meetingLink(item)}</div>
          </li>)}</ol>
        </>}
        {peers.length > 0 && <div className="experiment-related">
          <h4>{byDate ? 'Also on ' + experimentDate(report.date) : 'Other questions on the same dates'}</h4>
          {peers.map(({ other, update }) => <button key={other.key} type="button" className="area-card-link"
            onClick={() => jump(update, other.key)}>{other.question} →</button>)}
        </div>}
        {!!records?.length && <details className="experiment-related">
          <summary>Research records using these pages ({records.length})</summary>
          {records.map(r => <button type="button" key={r.id} className="area-card-link"
            onClick={() => { remember(); onRecord(r.id); window.scrollTo(0, 0) }}>{r.title} →</button>)}
        </details>}
      </>}
    </article>}
  </section>
}
