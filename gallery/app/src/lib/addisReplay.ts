import type { IdentifiedRun } from './fixedPmf.ts'
import { projection } from './sitePmf.ts'
import { pearson } from './stats.ts'

export const methods = ['Wide Huber', 'Standard', 'Narrow Huber'] as const
export type Winner = {
  method: string; index: number; seed: number; push: number; steps: number; misfit: number; cosine: number
  blanks: string[]; confirmed: number; candidates: number; k: number[]; profiles: number[][]; joint: number[][]
}
export type Replay = {
  inventory?: { eligible: number; excluded: number; blank: number; held: number }
  schema: string; ids: string[]; archived: number[][]; volume: number[]; fits: Winner[]
}
const vector = (a: number[], n: number) => Array.isArray(a) && a.length === n && a.every(v => Number.isFinite(v) && v >= 0)
export const totalMass = (a: number[]) => a.reduce((x, y) => x + y, 0)
const dominant = (a: number[]) => totalMass(a) > 0 ? a.indexOf(Math.max(...a)) : -1
/** The leading factor and how far it is ahead of the second, as a share of the filter's modelled organic matter. */
export function leading(a: number[]) {
  const index = dominant(a)
  if (index < 0) return null
  const second = a.reduce((best, v, i) => i !== index && (best < 0 || v > a[best]) ? i : best, -1)
  return { index, second, margin: (a[index] - a[second]) / totalMass(a) }
}
export const groups = ['All Addis', 'Additional', 'Archive matches'] as const
export type Group = typeof groups[number]
/** The changed-leader switch works on top of the group. */
export const inGroup = (r: { archived: unknown; changed: boolean }, group: Group, changed: boolean) =>
  (group === groups[0] || (group === groups[1]) === !r.archived) && (!changed || r.changed)
export const changedDominant = (a: number[], b: number[]) => dominant(a) >= 0 && dominant(b) >= 0 && dominant(a) !== dominant(b)

export function readReplay(run: IdentifiedRun): Replay {
  const data: Replay = JSON.parse(run.replay || 'null')
  const invalid = () => Error('Open the matching private bundle with the audited Addis replay.')
  if (data?.schema !== 'aeth-addis-replay/1' || !Array.isArray(data.ids) || data.ids.length !== 101 ||
      new Set(data.ids).size !== 101 || data.archived.length !== 101 || !data.archived.every(r => vector(r, 5)) ||
      !vector(data.volume, 101) || run.grid.length !== 1591 ||
      !data.ids.every((id, i) => id.startsWith('ETAD-') && run.byId.get(id)?.ref &&
        Math.abs(run.byId.get(id)!.volume - data.volume[i]) < 1e-6) || data.fits.length !== 3) throw invalid()
  const counts = data.inventory
  if (counts && (counts.eligible !== [...run.byId.keys()].filter(id => id.startsWith('ETAD-')).length ||
    ![counts.blank, counts.held, counts.excluded].every(n => Number.isInteger(n) && n >= 0))) throw invalid()
  for (const [i, f] of data.fits.entries()) {
    if (f.method !== ['robust_wide', 'standard', 'robust'][i] || !vector(f.k, 5) || f.profiles.length !== 5 ||
        !f.profiles.every(h => vector(h, run.grid.length)) || f.joint.length !== 101 || !f.joint.every(r => vector(r, 5)) ||
        f.blanks.length !== 12 || !f.blanks.every(id => /^ETAD-\d{4}-\d+$/.test(id)) ||
        !Number.isFinite(f.misfit) || Math.abs(compareMass(data.archived, f.joint).misfit - f.misfit) > 1e-9) throw invalid()
  }
  return data
}

export function compareMass(a: number[][], b: number[][]) {
  let sum = 0, error = 0, same = 0
  a.forEach((row, i) => {
    if (totalMass(row) > 0 && totalMass(b[i]) > 0 && dominant(row) === dominant(b[i])) same++
    row.forEach((v, j) => { sum += v * v; error += (v - b[i][j]) ** 2 })
  })
  return { same, misfit: Math.sqrt(error / sum), factors: a[0].map((_, j) => {
    const xs = a.map(x => x[j]), ys = b.map(x => x[j])
    const r = pearson(xs, ys)
    return { r2: r == null ? null : r * r, mae: totalMass(xs.map((x, i) => Math.abs(x - ys[i]))) / a.length }
  }) }
}

export function addisProjections(run: IdentifiedRun, data: Replay, winner: Winner, mode: number) {
  const h = winner.profiles.map(row => new Float64Array(row))
  const solve = projection(h, run.errors[mode])
  const archive = new Map(data.ids.map((id, i) => [id, i]))
  return [...run.byId].flatMap(([id, s]) => {
    if (!id.startsWith('ETAD-')) return []
    if (s.start || s.n !== run.grid.length) throw Error('The Addis replay requires complete spectra.')
    const norm = s.x.reduce((sum, x) => sum + x * x, 0)
    if (!norm) throw Error('A flat scan cannot be compared.')
    const r = solve(s.x, norm)
    const projected = r.coef.map((v, i) => v * winner.k[i] / s.volume)
    const i = archive.get(id)
    return [{ id, date: s.date, archived: i == null ? null : data.archived[i], joint: i == null ? null : winner.joint[i],
      changed: changedDominant(s.fits[mode].mass, projected), reference: s.fits[mode].mass, residual: s.fits[mode].residual!, projected, replayError: r.residual }]
  }).sort((a, b) => a.date.localeCompare(b.date) || a.id.localeCompare(b.id))
}
export type AddisRow = ReturnType<typeof addisProjections>[number]
