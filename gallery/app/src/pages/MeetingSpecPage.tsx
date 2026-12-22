import type { ReactNode } from 'react'
import { ExplainOnly } from '@/components/ChartFrame'
import { ExportState } from '@/components/ExportState'
import { BundleContext, Figure, type MeetingBundle } from '@/components/Figure'
import { MeetingFigureLink } from '@/components/MeetingFigureLink'
import { PageToc } from '@/components/PageToc'
import { SectionTitle } from '@/components/SectionTitle'
import { splitHeading } from '@/lib/heading'
import { useExport } from '@/lib/data'
import { useFilterKeep } from '@/lib/gallerySamples'
import { usePresentation } from '@/lib/presentation'
import { Markdown } from '@/lib/markdown'
import type { MeetingSpec } from '@/meetings/types'
import { sameTableFigures } from '@/meetings'

/**
 * Draws a declared meeting (src/meetings/*.meeting.ts): each section's text as
 * a panel, then its figures. The bundle is the exporter's tables and text; a
 * paragraph that is just "@key" is replaced by the bundle's text for that key.
 * The page intro and text-only sections (open items, next steps) are explanation:
 * panels shown only with the header's Explain toggle on. A section with figures
 * shows its title as a heading and puts its text under the first figure's "?"
 * (opened on every chart at once by Explain), with that figure's own description. A section marked `explain` is
 * an overview: it shows, figures and all, only with Explain on.
 */
export function MeetingSpecPage({ spec }: { spec: MeetingSpec }) {
  // exploring with All filters, a meeting with an all-filters run draws that bundle (text and all) instead
  const { filterSet } = useFilterKeep()
  const exploring = usePresentation() === 'exploring'
  const all = spec.allFilters && exploring && filterSet === 'all' ? spec.allFilters : null
  const { data, error } = useExport<MeetingBundle>(`meetings/${all ? all.id : spec.id}.json`, (b) =>
    b.schema_version !== 1 ? `schema_version ${b.schema_version}, expected 1` : !b.tables ? 'no tables' : null)
  if (!data) return <ExportState title={spec.title} what={`the ${spec.label} meeting data${all ? ' (all filters)' : ''}`} error={error} command={all ? all.command : spec.command} />
  const text = (t: string) => t.split(/\n\s*\n/).map((p) => {
    const m = /^@([\w-]+)$/.exec(p.trim())
    return m ? data.text[m[1]] ?? `*(no text “${m[1]}” in the bundle)*` : p
  }).join('\n\n')
  return (
    <BundleContext.Provider value={data}>
      <PageToc>
        {all && <p className="chart-note excluded-note">{all.about}</p>}
        {spec.allFilters && !all && exploring && <p className="chart-note">Samples → filter set: Published set, so this page shows the run on the poster's filters, as presented. All filters draws the same analysis on every filter.</p>}
        <TextPanel title={spec.title} note={`Data: ${data.generated_from}`}>
          {spec.intro && <Markdown text={text(spec.intro)} />}
        </TextPanel>
        {spec.sections.map((s) => {
          const figures = s.figures ?? []
          const body = s.text ? <Markdown text={text(s.text)} /> : null
          // a text-only section is a panel of its own; otherwise its text is the first figure's explanation
          const section = <div key={s.id} id={`sec-${spec.id}-${s.id}`}>
            {figures.length ? <SectionTitle>{s.title}</SectionTitle> : <TextPanel title={s.title}>{body}</TextPanel>}
            <div className={s.columns === 2 ? 'figure-pair' : undefined}>
              {figures.map((f, i) => <Figure key={f.id ?? i} {...f} about={i === 0 ? body : undefined}
                aside={f.id && Array.from(sameTableFigures.get(f.id) ?? [], id =>
                  <p key={id} className="chart-note">Compare the same table in <MeetingFigureLink id={id} />.</p>)} />)}
            </div>
          </div>
          return s.explain ? <ExplainOnly key={s.id}>{section}</ExplainOnly> : section
        })}
      </PageToc>
    </BundleContext.Provider>
  )
}

/** The page intro and sections without figures: explanation, shown only with Explain on (no "?" of their own). */
function TextPanel({ title, note, children }: { title: string; note?: string; children: ReactNode }) {
  const { topic, finding } = splitHeading(title)
  return (
    <ExplainOnly>
      <section className="panel">
        <header className="frame-head"><div><h2>{topic}</h2>{finding && <p className="frame-finding">{finding}</p>}{note && <p className="subtitle">{note}</p>}</div></header>
        {children}
      </section>
    </ExplainOnly>
  )
}
