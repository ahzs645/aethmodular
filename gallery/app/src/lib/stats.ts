import { isFiniteNumber, median, type Num } from '@ahzs645/graph-kit/stats'
export * from '@ahzs645/graph-kit/stats'
// numbers print with a true minus here (lib/format), not graph-kit's hyphen
export { fmt } from './format.ts'

/** Uncentred similarity of two nonnegative spectral shapes measured on the same channels. */
export function profileCosine(a: number[], b: number[]) {
  if (a.length !== b.length) throw Error('Profile grids differ.')
  let xy = 0, xx = 0, yy = 0
  for (let i = 0; i < a.length; i++) {
    xy += a[i] * b[i]
    xx += a[i] ** 2
    yy += b[i] ** 2
  }
  return xx && yy ? Math.min(1, xy / Math.sqrt(xx * yy)) : 0
}

/** Signed percent change on a positive reference scale. A nonpositive denominator has no relative interpretation here. */
export function percentChange(reference: Num, value: Num): number | null {
  if (!isFiniteNumber(reference) || reference <= 0 || !isFiniteNumber(value)) return null
  const change = 100 * ((value - reference) / reference)
  return Number.isFinite(change) ? change : null
}

/** Calendar-month points for the dashboard's headline and site sparklines, in time order. */
export function monthlyMedians(rows: readonly { date: string; [key: string]: unknown }[], field: string) {
  const months = new Map<string, number[]>()
  for (const row of rows) {
    const value = row[field]
    if (!row.date || !isFiniteNumber(value)) continue
    const key = row.date.slice(0, 7)
    const values = months.get(key)
    if (values) values.push(value)
    else months.set(key, [value])
  }
  return [...months].map(([key, values]) => ({ t: new Date(`${key}-15`), v: median(values) }))
    .sort((a, b) => +a.t - +b.t)
}
