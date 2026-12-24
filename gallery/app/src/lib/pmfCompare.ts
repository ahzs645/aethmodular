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

/**
 * When a factor's label may be carried from one window to the next. The step is weak when the two shapes match below
 * cosine 0.90, and ambiguous when trading partners with another factor would cost the pair less than 0.02 of cosine.
 * Either way the label still moves on (the best assignment is kept), and the history draws a break before that window.
 * On the study's 3-month calendar this marks 142 of 1,015 refitted factor steps: half the steps match above 0.996.
 */
export const chainRule = { cosine: .9, margin: .02 } as const
export type Step = { cosine: number; margin: number; weak: boolean; ambiguous: boolean; from: number }
export type Link = { index: number; step: Step | null }

/** Each factor's cosine to its partner, and what the closest rival assignment would give up. */
export function matchStep(a: number[][], b: number[][]) {
  const match = alignShapes(a, b)
  const score = a.map(row => b.map(other => profileCosine(row, other)))
  return match.map(({ index, cosine }, i) => {
    const margin = match.reduce((least, other, k) => k === i ? least :
      Math.min(least, cosine + other.cosine - score[i][other.index] - score[k][index]), Infinity)
    return { index, cosine, margin, weak: cosine < chainRule.cosine, ambiguous: margin < chainRule.margin }
  })
}

/**
 * Follow one site's factors from window to window. Row k starts as factor k of the first library; every later library is
 * matched to the previous available one, never to the first, so near-identical refits keep their names. A window
 * without a library is null and the chain steps over it. An unchanged library has no step.
 */
export function chainShapes(libraries: (Shapes | undefined)[]): (Link[] | null)[] {
  let last: { profiles: number[][]; rows: number[]; at: number } | null = null
  return libraries.map((lib, i) => {
    if (!lib) return null
    let links: Link[]
    if (!last || last.profiles.length !== lib.profiles.length) links = lib.profiles.map((_, k) => ({ index: k, step: null }))
    else if (last.profiles === lib.profiles) links = last.rows.map(index => ({ index, step: null }))
    else {
      const step = matchStep(last.profiles, lib.profiles), from = last.at
      links = last.rows.map(k => {
        const { index, ...rest } = step[k]
        return { index, step: { ...rest, from } }
      })
    }
    last = { profiles: lib.profiles, rows: links.map(l => l.index), at: i }
    return links
  })
}

/**
 * Across sites, the rows follow the left site's chain and each window's two libraries are matched one to one. Where the
 * left site has no library the right factor keeps the row it had in the nearest paired window. Over time, the rows
 * follow the chosen site's chain and the cosine is measured between that factor at the baseline and in each window;
 * `closest` names the row the baseline's factor resembles most when that is a different one.
 */
export function compareShapes(list: Snapshot[], side: 'left' | 'right' | 'both', baseline: number) {
  const overTime = side !== 'both'
  const track = side === 'right' ? 'right' : 'left'
  const chain = chainShapes(list.map(s => s[track]))
  const other = overTime ? chain : chainShapes(list.map(s => s.right))
  const rank = list.find(s => s[track])?.[track]?.profiles.length ?? (overTime ? 0 : list.find(s => s.right)?.right?.profiles.length ?? 0)
  const rowsOf = Array.from({ length: rank }, (_, k) => k)
  const pairs = list.map((s, i) => {
    const a = overTime ? list[baseline]?.[track] : s.left, b = overTime ? s[track] : s.right
    return a && b && !(overTime && !chain[i]) ? alignShapes(a.profiles, b.profiles) : null
  })
  // which of the right site's own rows each displayed row was last paired with, for windows with no left library
  const partner = list.map((_, i) => {
    const order = chain[i], right = other[i], pair = pairs[i]
    return !overTime && order && right && pair ? rowsOf.map(k => right.findIndex(l => l.index === pair[order[k].index].index)) : null
  })
  const nearest = (i: number) => {
    for (let k = i; k >= 0; k--) if (partner[k]) return partner[k]
    return partner.find(Boolean) ?? rowsOf
  }
  return list.map((current, i) => {
    const reference = overTime ? list[baseline] : current
    const a = reference[track], b = overTime ? current[track] : current.right
    const from = overTime ? chain[baseline] : chain[i], to = other[i], pair = pairs[i]
    const factors = rowsOf.map(k => {
      const left = from?.[k]?.index
      const right = overTime ? to?.[k]?.index : left != null && pair ? pair[left].index : to?.[nearest(i)![k]]?.index
      const cosine = a && b && left != null && right != null ? profileCosine(a.profiles[left], b.profiles[right]) : null
      const direct = overTime && left != null && pair ? pair[left].index : null
      const closest = direct != null && direct !== right ? to!.findIndex(l => l.index === direct) : null
      const step = chain[i]?.[k]?.step ?? null
      return { left, right, cosine, step, closest, broken: !!step && (step.weak || step.ambiguous) }
    })
    return { a, b, reference, current, factors, i }
  })
}
