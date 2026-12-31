/**
 * Where the filters went: a set of rows passed through a chart's cuts in order (dates, seasons, exclusions, the two
 * measurements), with the rows each cut removes. A row is lost once, at the first cut it fails, so the losses and what
 * is left always add up to the start. charts/correlation/FilterAttrition draws it.
 */
export interface AttritionCut<T> {
  key: string
  /** what a row that passes is, in words: "in the date range" */
  label: string
  keep: (r: T) => boolean
  /** list the cut even when it removes nothing (the measurements of the crossplot) */
  always?: boolean
}
export interface AttritionStep<T> { key: string; label: string; kept: T[]; lost: T[] }

/** the start, then every cut that removed something (or is `always` listed), in order */
export function attrition<T>(rows: readonly T[], cuts: readonly AttritionCut<T>[], start: { key: string; label: string }): AttritionStep<T>[] {
  const steps: AttritionStep<T>[] = [{ ...start, kept: [...rows], lost: [] }]
  let left: readonly T[] = rows
  for (const c of cuts) {
    const kept: T[] = [], lost: T[] = []
    for (const r of left) (c.keep(r) ? kept : lost).push(r)
    if (lost.length || c.always) steps.push({ key: c.key, label: c.label, kept, lost })
    left = kept
  }
  return steps
}
