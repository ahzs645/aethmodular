import { coefficients } from './fixedPmf.ts'

/** The bonfire night and the wind roses of the Every filter view: gallery/data/export_smoke_story.py. Lists are sorted and hold no filter IDs. */
export type Ranged = { mid: number; lo: number; hi: number }
type Strip = { value: number; all: number[] }
export type SmokeStory = {
  night: {
    /** hourly black carbon, µg/m³, from `first`; the filter ran 24 hours from `start` */
    first: string; bc: (number | null)[]; start: string
    lignin: Strip; potassium: Strip
    /** the published factors of that filter, % */
    published: Record<string, number>
    /** the evening's highest black carbon among all evenings */
    evening: { rank: number; n: number }
  }
  /** factor amounts by wind direction, as multiples of the month's mean */
  rose: { n: number; hours: number[]; sectors: string[]; wood: Ranged[]; charcoal: Ranged[] }
}
export const loadSmokeStory = async (): Promise<SmokeStory> => (await import('./smokeStory.json')).default as SmokeStory

/** Sorted values as dots stacked upwards where they would touch: positions along `x`, and each dot's row. */
export function stackDots(xs: number[], width: number) {
  const ends: number[] = []
  return xs.map(x => {
    let row = ends.findIndex(e => x - e >= width)
    if (row < 0) row = ends.length
    ends[row] = x
    return { x, row }
  })
}

const norm = (a: ArrayLike<number>) => Math.sqrt(Array.from(a).reduce((s, v) => s + v * v, 0))
export const unit = (profile: ArrayLike<number>) => { const n = norm(profile); return Float64Array.from(profile, v => v / n) }

/** How much of a unit-length target the mixture reproduces, %: 100 less the squared misfit, never under 0. */
export function match(target: Float64Array, parts: Float64Array[], amounts: number[]) {
  let miss = 0
  for (let i = 0; i < target.length; i++) miss += (target[i] - parts.reduce((s, p, j) => s + amounts[j] * p[i], 0)) ** 2
  return Math.max(0, 100 * (1 - miss))
}
/** The non-negative amounts that reproduce most of the target. */
export const bestMix = (target: Float64Array, parts: Float64Array[]) => Array.from(coefficients(parts, new Float64Array(target.length).fill(1))(target))
