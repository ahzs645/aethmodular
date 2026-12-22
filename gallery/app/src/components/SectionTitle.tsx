import { splitHeading } from '@/lib/heading'

/** The title of a section of a page: its topic as the heading, and what the section finds on the line under it. */
export function SectionTitle({ children }: { children: string }) {
  const { topic, finding } = splitHeading(children)
  return <>
    <h2 className={`meeting-section-title${finding ? ' has-finding' : ''}`}>{topic}</h2>
    {finding && <p className="section-finding">{finding}</p>}
  </>
}
