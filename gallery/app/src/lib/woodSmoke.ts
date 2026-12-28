/**
 * The narrow lignin peak of wood smoke near 1515 cm⁻¹, by site and calendar month. gallery/data/export_wood_smoke.py
 * writes woodSmoke.json from the public raw scans: means of at least four filters, never one filter's values.
 */
export type SmokeGroup = {
  n: number
  /** narrow peak as a percent of the whole bump, with its 5th to 95th percentile; null when the two shapes do not fit */
  share: number | null; lo: number | null; hi: number | null
  /** the narrow peak's height, thousandths of absorbance */
  height: number
  /** the mean scan less field blanks and a curved background, thousandths of absorbance, on `grid` */
  shape: number[]
}
export type SmokeLab = { label: string; n: number; lo: number; hi: number; shape: number[] }
export type SmokeSite = { site: string; blanks: number; year: SmokeGroup; months: (SmokeGroup | null)[] }
/** `limit` is the highest share of any coal smoke measured in the laboratory */
export type WoodSmoke = { grid: number[]; limit: number; lab: SmokeLab[]; sites: SmokeSite[] }

export const loadWoodSmoke = async (): Promise<WoodSmoke> => (await import('./woodSmoke.json')).default as WoodSmoke

export const smokeMonths = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'] as const

/** Wood smoke shows when the whole range is above every coal smoke. */
export const showsWood = (g: SmokeGroup | null | undefined, limit: number) => g?.lo != null && g.lo > limit

/** The shape with its top near 1515 to 1526 set to 1, so spectra of different strength can be compared. */
export function scaled(shape: number[], grid: number[]) {
  const top = Math.max(...shape.filter((_, i) => grid[i] >= 1505 && grid[i] <= 1535))
  return top > 0 ? shape.map(v => v / top) : shape
}
