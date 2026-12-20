import type { Experiment, ExperimentUpdate } from './experiments'
import type { HistoryRecord } from './investigationHistory'

export type BrowseOrder = 'topic' | 'date'
export interface ExperimentRow {
  key: string
  value: string
  label: string
  group: string
  date?: string
  guide?: Experiment
  record?: HistoryRecord
}

const reportDate = new Intl.DateTimeFormat('en-US', { year: 'numeric', month: 'short', day: 'numeric', timeZone: 'UTC' })
export const experimentDate = (date?: string | null) => date ? reportDate.format(new Date(date)) : 'No report date'
const searchable = (value: string) => value.toLowerCase().replace(/[,–—-]/g, ' ')
const updateText = (update: ExperimentUpdate) =>
  [update.date, experimentDate(update.date), update.title, update.detail].join(' ')

/** Both pickers read these groups. A topic has one entry per question, a date has one
 * entry per report. Same-day reports do not imply a scientific dependency. */
export function experimentGroups(studies: Experiment[], order: BrowseOrder, query: string, record?: HistoryRecord) {
  // Keep a month and day together so that 'Nov 9' does not also pick up Nov 19.
  const words = searchable(query).trim().match(/\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec) \d{1,2}\b|\S+/g) ?? []
  const matches = (fields: (string | undefined)[]) => {
    const text = searchable(fields.join(' '))
    return words.every(word => word.includes(' ') ? (text + ' ').includes(word + ' ') : text.includes(word))
  }
  const rows: ExperimentRow[] = []
  const byDate = order === 'date'
  for (const guide of studies) {
    const { key, question, topic, steps, updates = [] } = guide
    const common = [topic, question, guide.test, guide.finding, guide.limit, ...steps.map(step => step.label)]
    if (byDate && updates.length) {
      for (const update of updates) {
        if (matches([...common, updateText(update)])) {
          rows.push({ key, guide, value: key + '@' + update.date, date: update.date,
            label: update.title, group: experimentDate(update.date) })
        }
      }
    } else {
      const group = byDate ? experimentDate() : topic
      if (matches([...common, group, ...updates.map(updateText)])) rows.push({ key, value: key, guide, label: question, group })
    }
  }
  if (record && matches([record.title, record.question, record.summary, record.id, record.sourceDate ?? '',
    experimentDate(record.sourceDate), ...record.charts.map(c => c.label)])) {
    rows.push({ key: record.id, value: record.id, record, label: record.title, date: record.sourceDate ?? undefined,
      group: byDate ? experimentDate(record.sourceDate) : 'Study context' })
  }
  if (byDate) rows.sort((a, b) => (b.date ?? '').localeCompare(a.date ?? ''))
  const groups = new Map<string, ExperimentRow[]>()
  for (const row of rows) {
    if (!groups.has(row.group)) groups.set(row.group, [])
    groups.get(row.group)!.push(row)
  }
  return [...groups].map(([label, items]) => ({ label, items }))
}

/** Only link catalog records and guides that explicitly open the same gallery page. */
export function sharesPage(guide: Experiment, record: HistoryRecord) {
  return guide.steps.some(step => record.charts.some(chart =>
    step.tab === chart.tab && (step.meeting ?? step.page ?? null) === chart.page))
}
