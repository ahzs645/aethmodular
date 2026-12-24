import type { IdentifiedRun } from './fixedPmf'
import { defaults, fingerprint, planNetwork } from './networkPmf'
import { readTemporal } from './temporalPmf'

/** The study's saved calendars, checked against its own filters. They use every eligible filter, so any split's plan will do. */
export async function readStudies(run: IdentifiedRun, excluded: Readonly<Record<string, string>>) {
  const plan = planNetwork(run, defaults, excluded)
  const input = await fingerprint(run, plan)
  const batches = await Promise.all((run.temporal ?? []).map(s => readTemporal(s, plan, input)))
  return { plan, input, batches }
}
