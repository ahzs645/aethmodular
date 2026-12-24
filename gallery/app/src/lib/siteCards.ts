import { resolveField, whyMissing } from './fieldEquivalents.ts'
import { measuredRows } from './metricDefinition.ts'
import { describe, isFiniteNumber, monthlyMedians } from './stats.ts'
import { HIPS_BC, HIPS_VIEW_FIELDS } from './viewFields.ts'
import type { FilterRow } from './types.ts'

export const SORTS = ['Name', 'First field ↓', 'Filters ↓'] as const
export const COMPARISONS = ['Available', 'Matched', 'Linearised only'] as const
export type Comparison = typeof COMPARISONS[number]
export const PM_MASS = 'PM2.5 mass'
export const FTIR_EC = 'EC (FTIR)'
export const comparisonFields = (ec: string) => [PM_MASS, ec, HIPS_BC]

/** The same physical filters for all three measurements. No substitution from public BC or SSR. */
export function matchedFilters(rows: FilterRow[], ec: string, linearised?: ReadonlySet<string>) {
  const matched = measuredRows(rows, comparisonFields(ec))
  return linearised ? matched.filter(r => linearised.has(r.id)) : matched
}

/** Pooled filter statistics and the exact rows behind them. Never pool different methods. */
export function fieldSummary(rows: FilterRow[], field: string, hipsIds?: ReadonlySet<string>) {
  const contributors = measuredRows(rows, [field])
  const linearised = hipsIds && HIPS_VIEW_FIELDS.includes(field)
    ? contributors.filter(r => hipsIds.has(r.id)).length : null
  return { contributors, linearised, summary: describe(contributors.map(r => r[field] as number)) }
}

/** Site identity is the code, even if two sites share a city. */
function groupSites(rows: FilterRow[]) {
  const grouped = new Map<string, FilterRow[]>()
  for (const row of rows) {
    const site = grouped.get(row.code)
    if (site) site.push(row)
    else grouped.set(row.code, [row])
  }
  return grouped
}

export function siteCards(rows: FilterRow[], measured: FilterRow[], fields: string[], hipsIds?: ReadonlySet<string>) {
  const inventory = groupSites(measured)
  return [...groupSites(rows)].map(([code, own]) => {
    const { site, color } = own[0]
    const filters = measuredRows(own, [])
    const dates = filters.map(r => r.date).filter(Boolean).sort()
    const from = dates[0] ?? '', to = dates[dates.length - 1] ?? ''
    // Use the full site record to decide whether a method exists, even in a sparse date selection.
    const record = inventory.get(code) ?? own
    const has = (f: string) => record.some(r => isFiniteNumber(r[f]))
    const stats = fields.map(asked => {
      const { field, equivalent } = resolveField(asked, has)
      const { contributors, summary, linearised } = fieldSummary(own, field, hipsIds)
      const spark = monthlyMedians(contributors, field)
      const missing = summary ? undefined : has(field)
        ? { text: 'No measured values in the selected filters.', inSelection: true, source: undefined }
        : { ...whyMissing(asked, { name: site, date_min: from, date_max: to }, has('EC (TOR)') ? 'improve' : 'spartan', has), inSelection: false }
      return { asked, field, equivalent, contributors, summary, linearised, spark, missing }
    })
    return { code, site, color, n: filters.length, from, to, stats }
  })
}

export type SiteCard = ReturnType<typeof siteCards>[number]

export function sortCards(cards: SiteCard[], sort: typeof SORTS[number]) {
  const first = (c: SiteCard) => c.stats[0]?.summary?.median ?? -Infinity
  return [...cards].sort((a, b) => (sort === 'Filters ↓' ? b.n - a.n : sort === 'First field ↓' ? first(b) - first(a) : 0)
    || a.site.localeCompare(b.site) || a.code.localeCompare(b.code))
}
