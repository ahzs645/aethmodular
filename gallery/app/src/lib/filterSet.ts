import { baseFilterId } from '@/lib/filterId'

/**
 * Samples → filter set: which of the four focus sites' filters the gallery shows.
 *
 *   - all (default): every filter the gallery has for a focus site, the 189 of the original study table (filters.json)
 *     and every later one from the SPARTAN network data and the pages' own exports, wherever a page has them.
 *   - published: only the filters of the original study table (Addis 189, the "poster" filters), the set the
 *     published comparisons were made on. Other SPARTAN sites and IMPROVE are untouched.
 *
 * In the URL as `fset=pub`; `all` stays out of the link. A page shown As presented (a meeting) keeps its export.
 */
export type FilterSet = 'all' | 'pub'
export const FILTER_SETS: readonly FilterSet[] = ['all', 'pub']
export const parseFilterSet = (v: string | null | undefined): FilterSet => (v === 'pub' ? 'pub' : 'all')
export const filterSetParam = (s: FilterSet): string | null => (s === 'pub' ? 'pub' : null)
export const FILTER_SET_LABEL: Record<FilterSet, string> = { all: 'All filters', pub: 'Published set' }
export const OUTSIDE_PUBLISHED = 'outside the published set (Samples → filter set: Published set)'

/**
 * Is a filter outside the published set: one of the focus sites' filters (by its site-code prefix) that the original
 * study table does not have. Ids of other sites, IMPROVE samples and anything without a site prefix are never outside.
 */
export function outsidePublished(id: string | null | undefined, focusCodes: ReadonlySet<string>, published: ReadonlySet<string>): boolean {
  if (!id) return false
  const code = id.slice(0, id.indexOf('-'))
  if (!focusCodes.has(code)) return false
  return !published.has(id) && !published.has(baseFilterId(id))
}
