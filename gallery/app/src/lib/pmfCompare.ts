import { profileCosine } from './stats.ts'
import type { Library } from './networkPmf.ts'
import type { Temporal, WindowProfiles } from './temporalPmf.ts'

export type Shapes = Exclude<Library, { error: string }>
export type Snapshot = { date: string; cutoff: string; left?: Shapes; right?: Shapes; counts: [number, number] }
export const shapes = (l?: Library) => l && !('error' in l) ? l : undefined

/** Maximum total cosine under a one-to-one assignment, up to seven factors. Ties keep the first order. */
export function alignShapes(a: number[][], b: number[][]) {
  const n = a.length
  if (n !== b.length || !n || n > 7) throw Error('Choose libraries with the same factor count.')
  const scores = a.map(row => b.map(other => profileCosine(row, other)))
  const best = new Float64Array(1 << n).fill(-Infinity)
  const choice = new Int8Array(best.length)
  best[best.length - 1] = 0
  for (let used = best.length - 2; used >= 0; used--) {
    let i = 0
    for (let bits = used; bits; bits &= bits - 1) i++
    for (let j = 0; j < n; j++) {
      if ((used & (1 << j)) !== 0) continue
      const total = scores[i][j] + best[used | (1 << j)]
      if (total > best[used]) { best[used] = total; choice[used] = j }
    }
  }
  let mask = 0
  return a.map((_, i) => {
    const index = choice[mask]
    mask |= 1 << index
    return { index, cosine: scores[i][index] }
  })
}

export function snapshots(data: Temporal, pack: WindowProfiles, i: number, j: number): Snapshot[] {
  const map = new Map<string, Shapes>()
  for (const fit of pack.fits) {
    if (fit.source !== data.sites[i] && fit.source !== data.sites[j]) continue
    const lib = shapes(fit.library)
    if (lib) for (const date of fit.tests) map.set(fit.source + date, lib)
  }
  return data.periods.map(p => ({ date: p.first, cutoff: p.cut, counts: [p.train[i], p.train[j]],
    left: map.get(data.sites[i] + p.first), right: map.get(data.sites[j] + p.first) }))
}

/** Keep the left site's first available ordering stable, then pair each window independently. */
export function compareShapes(list: Snapshot[], side: 'left' | 'right' | 'both', baseline: number) {
  const overTime = side !== 'both'
  const track = side === 'right' ? 'right' : 'left'
  const anchor = list.find(s => s[track])?.[track]
  const other = overTime ? undefined : list.find(s => s.right)?.right
  return list.map((current, i) => {
    const reference = overTime ? list[baseline] : current
    const a = reference[track], b = overTime ? current[track] : current.right
    const order = a && anchor ? alignShapes(anchor.profiles, a.profiles) : null
    const pair = a && b ? alignShapes(a.profiles, b.profiles) : null
    const fallback = !a && b && other && !overTime ? alignShapes(other.profiles, b.profiles) : null
    const factors = (anchor ?? other)?.profiles.map((_, k) => {
      const left = order?.[k].index
      const match = left == null ? null : pair?.[left]
      const right = match?.index ?? fallback?.[k].index
      return { left, right, cosine: match?.cosine ?? null }
    }) ?? []
    return { a, b, reference, current, factors, i }
  })
}
