import { isFiniteNumber } from '../../../lib/stats.ts'
import type { Day } from './data'
import type { FilterRow } from '../../../lib/types'

/** Daily bins store local calendar labels. Never infer active collection hours from them. */
export function dailyIr(days: readonly Day[]) {
  const ir = new Map(days.map(d => [d.start.slice(0, 10), d.bc.IR]))
  return (date: string) => {
    const start = Date.parse(date.slice(0, 10) + 'T00:00:00Z')
    if (!Number.isFinite(start)) return []
    return [-1, 0, 1].flatMap(offset => {
      const day = new Date(start + offset * 864e5).toISOString().slice(0, 10)
      const value = ir.get(day)
      return isFiniteNumber(value) ? [{ day, value, offset }] : []
    })
  }
}

export function matchPairs(rows: readonly FilterRow[], all: Record<string, Day[]>) {
  const lookups = new Map(Object.entries(all).map(([code, days]) => [code, dailyIr(days)]))
  return rows.flatMap(row => {
    if (!isFiniteNumber(row['HIPS Fabs']) || !isFiniteNumber(row['EC (FTIR)'])) return []
    const matches = row.date ? lookups.get(row.code)?.(row.date) : undefined
    const status = !matches || !row.date ? 'Unknown' : matches.some(m => m.offset === 0)
      ? 'Same day' : matches.length ? 'Nearby only' : 'No match'
    return [{ id: row.id, site: row.site, date: row.date, matches, status }]
  })
}
