/**
 * A question worked on over several dated pages has one main page to start from; the rest stay as the records they
 * are (their links and figures do not change). components/SeriesNote says so at the top of each, and the page lists
 * tag the main one.
 */
export interface SeriesPage { tab: string; page: string }
export interface PageSeries { topic: string; main: SeriesPage; records: readonly SeriesPage[]; studies: readonly SeriesPage[] }

const meeting = (page: string): SeriesPage => ({ tab: 'meeting', page })
const study = (page: string): SeriesPage => ({ tab: 'hips-loading', page })

export const PAGE_SERIES: readonly PageSeries[] = [{
  topic: 'HIPS on dark filters',
  main: meeting('hips-parts'),
  records: ['hips-linearise', 'hips-network-20261111', 'hips-procedure-20261111', 'hips-seasons-20261111', 'hips-story', 'hips-checks', 'hips-warren'].map(meeting),
  studies: ['spartan-curve', 'hips-paper', 'ceiling-evidence', 'alpha-tau', 'filter-checks'].map(study),
}]

const same = (a: SeriesPage, tab: string, page?: string) => a.tab === tab && a.page === page

/** the series a page belongs to and its place in it; null for a page that stands alone */
export function seriesOf(tab: string, page?: string): { series: PageSeries; role: 'main' | 'record' | 'study' } | null {
  for (const series of PAGE_SERIES) {
    if (same(series.main, tab, page)) return { series, role: 'main' }
    if (series.records.some((p) => same(p, tab, page))) return { series, role: 'record' }
    if (series.studies.some((p) => same(p, tab, page))) return { series, role: 'study' }
  }
  return null
}
