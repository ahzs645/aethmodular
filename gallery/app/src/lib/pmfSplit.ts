/**
 * How the wood and charcoal split of the 2023 Addis solution moves with the choice of field blanks. Aggregates only:
 * the share of modelled organic matter (%) over many refits, each on 12 of the 19 blanks (wide Huber loss, best
 * unrotated fit per blank set, 398 channels). Add a row here to add one to the chart.
 */
export type Span = { lo: number; mid: number | null; hi: number }
export type SplitRow = {
  key: string; label: string; fits: number; note: string
  /** what lo to hi covers: the 5th to 95th percentile unless the row says otherwise */
  range?: string
  wood: Span; charcoal: Span; sum: Span
}
export const splitParts = [
  { key: 'wood', label: 'Wood', factor: 'Wood Burning' }, { key: 'charcoal', label: 'Charcoal', factor: 'Charcoal' },
  { key: 'sum', label: 'Wood + charcoal', factor: null },
] as const
export type SplitPart = typeof splitParts[number]['key']

export const published: Record<SplitPart, number> = { wood: 24.8, charcoal: 35.9, sum: 60.7 }
export const splitRows: SplitRow[] = [
  { key: 'kept', label: 'Kept: match the paper', fits: 3376, note: 'All three losses. Chosen because they reproduce the published amounts.',
    range: 'reported range, no median recorded',
    wood: { lo: 19.4, mid: null, hi: 23.2 }, charcoal: { lo: 33.9, mid: null, hi: 37.9 }, sum: { lo: 56.0, mid: null, hi: 59.7 } },
  { key: 'shapes', label: 'Same five shapes', fits: 29067, note: 'All five shapes at cosine 0.9 or more to the ones recovered from the published amounts.',
    wood: { lo: 9.6, mid: 15.6, hi: 20.0 }, charcoal: { lo: 36.4, mid: 40.6, hi: 44.8 }, sum: { lo: 54.2, mid: 55.9, hi: 57.1 } },
  { key: 'all', label: 'All blank sets', fits: 50388, note: 'Every choice of 12 of the 19 blanks.',
    wood: { lo: 5.4, mid: 13.1, hi: 42.0 }, charcoal: { lo: 23.9, mid: 42.3, hi: 47.7 }, sum: { lo: 53.0, mid: 55.3, hi: 65.7 } },
  { key: 'df43', label: 'All, baseline 4/3', fits: 50388, note: 'Every blank set again, on spectra corrected with AIRSpec splines of 4 and 3 degrees of freedom instead of 6 and 4.',
    wood: { lo: 9.5, mid: 11.9, hi: 13.9 }, charcoal: { lo: 39.3, mid: 40.7, hi: 42.5 }, sum: { lo: 51.5, mid: 52.6, hi: 53.7 } },
  { key: 'df85', label: 'All, baseline 8/5', fits: 50388, note: 'Every blank set again, on spectra corrected with AIRSpec splines of 8 and 5 degrees of freedom instead of 6 and 4.',
    wood: { lo: 7.6, mid: 41.2, hi: 51.0 }, charcoal: { lo: 23.0, mid: 24.7, hi: 48.9 }, sum: { lo: 55.4, mid: 64.9, hi: 77.4 } },
]
