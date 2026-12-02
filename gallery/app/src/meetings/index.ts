import type { MeetingSpec } from './types'
import { MONTHS } from '@/lib/theme'

/** a meeting's name in the picker: its date as month, day, year, e.g. "Oct 28, 2026" (from the ISO date, no time zone) */
export const meetingLabel = (iso: string, short?: string) => {
  const [y, m, d] = iso.split('-').map(Number)
  return `${MONTHS[m - 1]} ${d}, ${y}` + (short ? ` · ${short}` : '')
}

/** Every `*.meeting.ts` in this folder, newest first, each named by its date (meetingLabel). */
const modules = import.meta.glob<{ default: MeetingSpec }>('./*.meeting.ts', { eager: true })
export const SPEC_MEETINGS: MeetingSpec[] = Object.values(modules).map((m) => ({ ...m.default, label: meetingLabel(m.default.date, m.default.short) }))
  .sort((a, b) => b.date.localeCompare(a.date))

/** Stable chart destinations shared by the research map and meeting cross-references. */
export const meetingFigures = new Map(SPEC_MEETINGS.flatMap(meeting => meeting.sections.flatMap(section =>
  (section.figures ?? []).flatMap(figure => figure.id ? [[figure.id, { meeting, figure }] as const] : []))))

/** One declaration for a pair, with navigation available from either dated figure. */
export const sameTableFigures = new Map<string, Set<string>>()
for (const [id, { figure }] of meetingFigures) {
  if (!figure.sameTableAs) continue
  for (const [from, to] of [[id, figure.sameTableAs], [figure.sameTableAs, id]]) {
    const peers = sameTableFigures.get(from) ?? new Set<string>()
    peers.add(to)
    sameTableFigures.set(from, peers)
  }
}
