import { correction, DEFAULT_PAST_TAU, filterInScope, linearBcFrom, type CutMode } from './hipsLinearise.ts'
import type { NetFilter } from './hipsRules.ts'

export const GUIDE_STEPS = {
  improve: 'IMPROVE and TOR EC',
  addis: 'Addis and FTIR EC',
  cutoff: 'Choosing a flag',
  network: 'SPARTAN sites',
  light: 'Light through a deposit',
  equation: 'One filter, step by step',
  compare: 'Before and after',
  report: 'Reporting and QC',
}
export type GuideStep = keyof typeof GUIDE_STEPS
export const GUIDE_ORDER = Object.keys(GUIDE_STEPS) as GuideStep[]
export const TRIAL_CUTS = [0.30, 0.35, DEFAULT_PAST_TAU]
export const GUIDE_RULES = ['all', 'step', 'excess'] as const
export type GuideRule = typeof GUIDE_RULES[number]
export const RULE_NAMES = { all: 'Full inverse on all', step: 'Full above cut', excess: 'Continuous above cut' }

export function trialCut(value: string) {
  const n = Number(value)
  return n >= 0.1 && n <= 1.5 ? n : DEFAULT_PAST_TAU
}

/** The flag stays fixed when the reader changes the curve or the adjustment. */
export function flagCounts(filters: readonly NetFilter[], cut: number) {
  const bySite = new Map<string, number>()
  let total = 0
  for (const f of filters) if (filterInScope(f.tau, 'past', cut)) {
    bySite.set(f.code, (bySite.get(f.code) ?? 0) + 1)
    total++
  }
  return { bySite, total }
}

export function trialRule(rule: GuideRule, cut: number) {
  const mode: CutMode = rule === 'excess' ? 'excess' : 'step'
  return { from: rule === 'all' ? null : cut, mode }
}

/** Use the same factor as the comparison, including its boundary and undefined inverse. */
export function trialReading(tau: number, ceiling: number, rule: GuideRule, cut: number) {
  const { from, mode } = trialRule(rule, cut)
  const factor = linearBcFrom({ tau, hips_bc: 1 }, ceiling, from, mode)
  return { flagged: filterInScope(tau, 'past', cut), full: correction(tau, ceiling), factor, adjusted: tau * factor }
}
