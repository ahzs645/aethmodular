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
