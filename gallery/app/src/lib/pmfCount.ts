/**
 * How many factors the Addis spectra support: 245 filters, 398 channels, quadratic loss, three starts. Aggregates only.
 * A factor repeats when the two halves of a random split by whole months, each fitted alone, give the same shape
 * (cosine above 0.9). Shares are of the fitted signal, not of organic matter.
 */
import type { Span } from './pmfSplit'

export const errorModels = ['Blanks', 'Blanks + 10%'] as const
export type ErrorModel = typeof errorModels[number]

/** percent of 100 splits in which every factor repeats, by number of factors */
export const repeats: Record<ErrorModel, { AIRSpec: Record<string, number>; VIBES: Record<string, number> }> = {
  Blanks: { AIRSpec: { 4: 98, 5: 11, 6: 9, 7: 1 }, VIBES: { 4: 78, 5: 29, 6: 7, 7: 2 } },
  'Blanks + 10%': { AIRSpec: { 4: 85, 5: 16, 6: 4 }, VIBES: { 4: 73, 5: 15, 6: 11 } },
}

/** `sum` is wood and charcoal: one factor of the four-factor fit, two factors added in the five-factor fit */
export type CountRow = { factor: string; repeat: number | null; share: Span }
const row = (factor: string, repeat: number | null, lo: number, mid: number, hi: number): CountRow => ({ factor, repeat, share: { lo, mid, hi } })
/** AIRSpec 6/4. The dot is the fit to all filters, the bar the 5th to 95th percentile over 100 resamples of whole months. */
export const factorRows: Record<ErrorModel, Record<'4' | '5', CountRow[]>> = {
  Blanks: {
    4: [row('Fossil Fuel Combustion', 100, 31.4, 34.8, 42.0), row('Polluted Marine', 100, 26.9, 34.2, 37.5),
      row('Sea Salt Mixed', 98, 8.2, 10.1, 14.6), row('sum', 100, 19.1, 21.0, 22.1)],
    5: [row('Fossil Fuel Combustion', 100, 21.2, 27.6, 40.2), row('Polluted Marine', 99, 16.8, 36.4, 37.9),
      row('Sea Salt Mixed', 83, 2.8, 7.9, 12.4), row('Wood Burning', 23, 4.6, 6.6, 20.1), row('Charcoal', 21, 9.0, 21.4, 27.7),
      row('sum', null, 22.6, 28.0, 45.5)],
  },
  'Blanks + 10%': {
    4: [row('Fossil Fuel Combustion', 100, 39.5, 43.2, 47.0), row('Polluted Marine', 100, 23.0, 26.2, 29.7),
      row('Sea Salt Mixed', 85, 9.5, 11.4, 15.9), row('sum', 100, 17.9, 19.2, 19.9)],
    5: [row('Fossil Fuel Combustion', 100, 30.6, 38.1, 45.6), row('Polluted Marine', 100, 19.6, 25.6, 28.2),
      row('Sea Salt Mixed', 83, 5.2, 8.7, 13.8), row('Wood Burning', 61, 4.6, 7.1, 20.3), row('Charcoal', 19, 5.4, 20.5, 22.7),
      row('sum', null, 21.6, 27.6, 33.1)],
  },
}

/** Rank R² of each measurement predicted from the four amounts with whole months left out, blank errors.
 * `diff` is the 95 % interval of VIBES minus AIRSpec over resampled months. */
export const baselineTests: { name: string; n: number; airspec: number; vibes: number; diff: [number, number] }[] = [
  { name: 'PM2.5 mass', n: 244, airspec: 0.71, vibes: 0.78, diff: [0.01, 0.13] },
  { name: 'Ammonium', n: 230, airspec: 0.55, vibes: 0.67, diff: [0.06, 0.20] },
  { name: 'HIPS absorption', n: 231, airspec: 0.51, vibes: 0.66, diff: [0.08, 0.24] },
  { name: 'Sulfate', n: 241, airspec: 0.52, vibes: 0.61, diff: [0.01, 0.20] },
  { name: 'Potassium', n: 244, airspec: 0.63, vibes: 0.60, diff: [-0.09, 0.02] },
  { name: 'Zinc', n: 244, airspec: 0.42, vibes: 0.43, diff: [-0.04, 0.06] },
  { name: 'Silicon', n: 244, airspec: 0.81, vibes: 0.44, diff: [-0.50, -0.26] },
]
export const verdict = ([lo, hi]: [number, number]) => lo > 0 ? 'VIBES better' : hi < 0 ? 'AIRSpec better' : 'No clear difference'

/** The same half-split test at every site with at least 60 filters over 8 months, on AIRSpec 6/4. */
export const siteRanks = [2, 3, 4, 5] as const
/** which field blanks set the error at each wavenumber: the 19 from Addis, or the site's own (10 to 41) */
export const siteErrors = ['Both', 'Addis blanks', 'Own blanks'] as const
export type SiteError = typeof siteErrors[number]
/** percent of 50 splits in which every factor repeats, for each of siteRanks */
export type SiteCount = { site: string; n: number; months: number; addis: number[]; own: number[] }
/** a number of factors holds when every factor repeats in at least this percent of the splits */
export const holds = 80
/** `Both` is the lower of the two, so a number holds only when it does under either choice */
export const siteRow = (s: SiteCount, e: SiteError) => e === 'Addis blanks' ? s.addis : e === 'Own blanks' ? s.own : s.addis.map((v, i) => Math.min(v, s.own[i]))
/** the largest number of factors that holds, or null */
export const mostFactors = (counts: number[]) => siteRanks.filter((_, i) => counts[i] >= holds).pop() ?? null
/** how many sites hold this number of factors */
export const sitesHolding = (k: typeof siteRanks[number], e: SiteError = 'Both') => siteCounts.filter(s => siteRow(s, e)[siteRanks.indexOf(k)] >= holds).length
// site rows: begin
export const siteCounts: SiteCount[] = [
  { site: 'ETAD', n: 245, months: 38, addis: [100, 90, 94, 2], own: [100, 94, 88, 6] },
  { site: 'TWTA', n: 226, months: 32, addis: [100, 38, 28, 4], own: [100, 64, 46, 24] },
  { site: 'CLST', n: 215, months: 19, addis: [100, 96, 92, 14], own: [100, 90, 24, 26] },
  { site: 'ZAPR', n: 212, months: 40, addis: [100, 100, 86, 18], own: [100, 100, 50, 12] },
  { site: 'ZAJB', n: 208, months: 33, addis: [100, 82, 26, 8], own: [100, 56, 26, 18] },
  { site: 'INDH', n: 207, months: 24, addis: [92, 70, 24, 4], own: [62, 86, 54, 14] },
  { site: 'CHTS', n: 184, months: 29, addis: [98, 34, 2, 4], own: [100, 12, 2, 0] },
  { site: 'TWKA', n: 175, months: 26, addis: [100, 30, 44, 4], own: [100, 20, 60, 12] },
  { site: 'USPA', n: 165, months: 18, addis: [100, 12, 14, 6], own: [100, 16, 14, 8] },
  { site: 'ILNZ', n: 148, months: 25, addis: [84, 2, 88, 44], own: [56, 10, 60, 42] },
  { site: 'ILHA', n: 145, months: 26, addis: [94, 22, 44, 14], own: [86, 24, 24, 10] },
  { site: 'KRUL', n: 129, months: 42, addis: [100, 94, 14, 10], own: [100, 100, 4, 2] },
  { site: 'CLTA', n: 126, months: 14, addis: [80, 26, 32, 14], own: [68, 28, 16, 0] },
  { site: 'AUMN', n: 111, months: 37, addis: [52, 22, 38, 10], own: [98, 10, 20, 14] },
  { site: 'INJA', n: 106, months: 12, addis: [92, 20, 60, 8], own: [100, 24, 62, 4] },
  { site: 'PRFJ', n: 83, months: 32, addis: [100, 94, 44, 18], own: [100, 96, 40, 34] },
  { site: 'AEAZ', n: 72, months: 25, addis: [82, 80, 98, 50], own: [66, 70, 96, 44] },
  { site: 'USSL', n: 69, months: 9, addis: [100, 96, 14, 4], own: [100, 94, 28, 10] },
  { site: 'USNO', n: 62, months: 24, addis: [100, 36, 26, 16], own: [100, 22, 28, 8] },
]
/** Addis cut to fewer random filters, redrawn for every split: what sample size alone does */
export const smallerAddis: { n: number; counts: number[] }[] = [
  { n: 245, counts: [100, 90, 94, 2] },
  { n: 200, counts: [100, 90, 92, 12] },
  { n: 150, counts: [100, 86, 96, 12] },
  { n: 100, counts: [100, 64, 66, 12] },
  { n: 60, counts: [100, 66, 44, 8] },
]
// site rows: end
