import type { ReactNode } from 'react'
import { useHeaderNav } from '@/lib/headerNav'
import { meetingFigures } from '@/meetings'

export function MeetingFigureLink({ id, children }: { id: string; children?: ReactNode }) {
  const nav = useHeaderNav()
  const target = meetingFigures.get(id)
  if (!target || !nav) return null
  const { meeting, figure } = target
  return <button type="button" className="area-card-link" title={figure.title}
    onClick={() => nav.goTo({ tab: 'meeting', meeting: meeting.id, id })}>
    {children ?? meeting.label}
  </button>
}
