/** What the Single and Repeated transfer views share: the measures, the weak-signal rule and the pair verdict (pure). */
import { transferRule } from './temporalPmf.ts'

export const measures = ['Median error', '90th percentile', 'Gap to local', 'Within limit', 'Test windows'] as const
export type Measure = typeof measures[number]
/** Within limit needs every test's error, which a saved calendar does not keep; Test windows counts calendar blocks. */
export const measuresFor = (repeated: boolean) => measures.filter(m => m !== (repeated ? 'Within limit' : 'Test windows'))
export const measureIn = (repeated: boolean, m: Measure): Measure => measuresFor(repeated).includes(m) ? m : 'Median error'

/** Where the colours stop, and how a cell is written. Shares and errors are fractions. */
export function measureScale(m: Measure, windows = 1): { domain: [number, number]; unit: string } {
  switch (m) {
    case 'Gap to local': return { domain: [-.1, .1], unit: ' (pp)' }
    case 'Within limit': return { domain: [0, 1], unit: ' (%)' }
    case 'Test windows': return { domain: [0, windows], unit: '' }
    case '90th percentile': return { domain: [0, .5], unit: ' (%)' }
    default: return { domain: [0, .3], unit: ' (%)' }
  }
}

/** At least half the target's own tests fitted no amplitude: every library then scores the same there, good or bad. */
export const weakSignal = (local: { zero: number } | null | undefined, tests: number) =>
  !!local && tests > 0 && local.zero * 2 >= tests

/** One library at the other site, with one result per blank weighting (null: no usable fit). */
export type Direction = {
  from: string; to: string; trained: number; tested: number
  visiting: { error: number; gap: number | null; zero: number }[] | null
  local: { error: number; zero: number }[] | null
}
export type Verdict = { label: 'Candidate' | 'Keep local' | 'Limited overlap'; why: string }

const list = (a: string[]) => a.length < 2 ? a.join('') : a.slice(0, -1).join(', ') + ' and ' + a[a.length - 1]

/**
 * A two-way verdict on one train and test split, by the same limits as the regional check: both libraries must stay
 * within the allowed gap at the other site under both weightings. A single split never tests a pooled fit.
 */
export function pairVerdict(directions: Direction[], tolerance: number): Verdict {
  const short = directions.filter(d => d.trained < transferRule.train || d.tested < transferRule.test)
  if (short.length) return { label: 'Limited overlap', why: 'Each site needs ' + transferRule.train + ' training and ' +
    transferRule.test + ' test filters. Short: ' + list(short.map(d => d.from + ' (' + d.trained + ' trained) to ' + d.to + ' (' + d.tested + ' tested)')) + '.' }
  const reasons = directions.flatMap(d => {
    const { visiting: v, local: l } = d
    const at = d.from + ' profiles at ' + d.to
    if (!v || !l) return [at + ' have no usable fit']
    const out: string[] = []
    if ([...v, ...l].some(x => x.zero * 2 >= d.tested)) out.push('at least half the tests at ' + d.to + ' fitted zero')
    if (l.some(x => x.error > transferRule.error)) out.push(d.to + '’s own profiles miss by more than ' + 100 * transferRule.error + ' %')
    const worst = Math.max(...v.map(x => x.gap ?? Infinity))
    if (worst > tolerance) out.push(at + (Number.isFinite(worst) ? ' add ' + (100 * worst).toFixed(1) + ' pp of error' : ' have no local comparison'))
    else if (v.some(x => x.error > transferRule.error)) out.push(at + ' miss by more than ' + 100 * transferRule.error + ' %')
    return out
  })
  const unique = [...new Set(reasons)]
  if (unique.length) return { label: 'Keep local', why: list(unique).replace(/^./, c => c.toUpperCase()) + '.' }
  return { label: 'Candidate', why: 'Both libraries stay within ' + 100 * tolerance + ' pp of the local one under both weightings. Check the pooled fit over time before using it.' }
}

/** The verdict over a calendar, from the regional screen's window results (lib/temporalPmf screenPair). */
export function windowVerdict(r: { label: string; support: number; windows: number; details: {
  eligible: boolean; pass: boolean; capped: boolean; local: boolean; transfer: boolean; pooled: boolean }[] }, pooled: boolean, minimum: number): Verdict {
  const label = r.label as Verdict['label']
  if (label === 'Limited overlap') return { label, why: 'Only ' + r.windows + ' of the ' + minimum + ' windows needed have ' +
    transferRule.train + ' training and ' + transferRule.test + ' test filters at both sites.' }
  const failed = r.details.filter(d => d.eligible && !d.pass)
  const count = (n: number, what: string) => n ? [what + ' in ' + n] : []
  const reasons = [...count(failed.filter(d => !d.local).length, 'the local profiles'), ...count(failed.filter(d => !d.transfer).length, 'a visiting library'),
    ...count(failed.filter(d => !d.pooled).length, 'the pooled fit'), ...count(failed.filter(d => d.capped).length, 'the sweep cap')]
  return { label, why: r.support + ' of ' + r.windows + ' eligible windows pass in both directions under both weightings' +
    (reasons.length ? '. Failures: ' + list(reasons) : '') + '.' + (pooled ? '' : ' These sites have no pooled fit, so pooling is untested.') }
}
