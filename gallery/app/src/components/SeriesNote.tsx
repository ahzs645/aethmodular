import type { AreaPage } from '@/components/AreaHeader'
import { seriesOf, type SeriesPage } from '@/lib/pageSeries'

/**
 * One line at the top of a page that is part of a series (lib/pageSeries): a dated record points to the main page,
 * and the main page lists the records and studies behind it. `find` looks a page up in this build, so a page a share
 * build leaves out is not offered.
 */
export function SeriesNote({ tab, page, find, onOpen }: {
  tab: string; page?: string; find: (p: SeriesPage) => AreaPage | undefined; onOpen: (tab: string, page: string) => void
}) {
  const at = seriesOf(tab, page)
  if (!at) return null
  const link = (p: SeriesPage) => {
    const it = find(p)
    return it ? <button key={`${p.tab}/${p.page}`} type="button" className="series-link" title={it.title} onClick={() => onOpen(p.tab, p.page)}>
      {it.topic ?? it.label}{it.group ? <span> {it.group}</span> : null}</button> : null
  }
  if (at.role !== 'main') {
    const main = link(at.series.main)
    return main && <p className="series-note"><strong>{at.role === 'record' ? 'Dated record.' : 'Supporting study.'}</strong> Start with {main}, the main page on this question.</p>
  }
  const records = at.series.records.map(link).filter(Boolean), studies = at.series.studies.map(link).filter(Boolean)
  if (!records.length && !studies.length) return null
  return <details className="series-note">
    <summary><strong>Main page</strong> on this question · {records.length + studies.length} pages behind it</summary>
    {records.length > 0 && <div className="series-list"><span>Dated records</span>{records}</div>}
    {studies.length > 0 && <div className="series-list"><span>Studies</span>{studies}</div>}
  </details>
}
