import type { TemporalRun } from './temporalPmf'
import type { Experiment } from './networkPmf'
import { baseFilterId } from './filterId'
import type { Comparison } from './sitePmf'
import type { FilterRow } from './types'
import { createContext, useContext, useMemo, useState } from 'react'
import { useSearchParam } from './url'
import { useLoaded } from './data'
import { fixedFields, followWeights, maxPackBytes, qualityLimit, qualityRules as rules, type IdentifiedRun } from './fixedPmf'

/** An optional local dev server can offer a bundle. Static builds only accept a file pick. */
declare const __LOCAL_PMF__: boolean

async function score(file: File | null): Promise<IdentifiedRun> {
  if (file && file.size > maxPackBytes) throw Error('The PMF file exceeds 256 MiB.')
  let buffer: ArrayBuffer
  if (file) buffer = await file.arrayBuffer()
  else {
    if (!import.meta.env.DEV || !__LOCAL_PMF__) throw Error('Choose a local PMF file.')
    const response = await fetch('/__local-pmf', { headers: { 'X-Gallery-PMF': '1' }, cache: 'no-store' })
    if (!response.ok) throw Error('Local PMF file unavailable. Choose a file manually.')
    buffer = await response.arrayBuffer()
  }
  return new Promise((resolve, reject) => {
    const worker = new Worker(new URL('./fixedPmf.worker.ts', import.meta.url), { type: 'module' })
    worker.onmessage = ({ data }) => {
      worker.terminate()
      if (data.error) reject(Error(data.error))
      else resolve(data.run)
    }
    worker.onerror = () => { worker.terminate(); reject(Error('The PMF worker failed to start.')) }
    worker.postMessage(buffer, [buffer])
  })
}

const modes = ['Reference', 'Alternative'] as const
type Source = File | 'local'
export function useFixedSession() {
  const [source, setSource] = useState<{ files: Source[]; index: number; revision: number }>({
    files: import.meta.env.DEV && __LOCAL_PMF__ ? ['local'] : [], index: 0, revision: 0,
  })
  const file = source.files[source.index]
  const [temporalRun, setTemporalRun] = useState<TemporalRun | null>(null)
  const [experiment, setExperiment] = useState<Experiment | null>(null)
  const [comparison, setComparison] = useState<Comparison | null>(null)
  const [expected, setExpected] = useSearchParam<string>('fixed.version', '')
  const [weight, setWeight] = useSearchParam<typeof modes[number]>('fixed.weights', modes[0], modes)
  const [rule, setRule] = useSearchParam<typeof rules[number]>('fixed.limit', rules[0], rules)
  // the limit to go back to when Follow weights is turned off
  const [kept, setKept] = useSearchParam<string>('fixed.unlinked', '')
  const [custom, setCustom] = useSearchParam<string>('fixed.percent', '10')
  // Settle an empty load on unload so no previous scan buffer is retained by the hook.
  const { data: run, loading, error } = useLoaded(String(source.revision), async () =>
    file ? score(file === 'local' ? null : file) : null)
  const mode = modes.indexOf(weight)
  const percent = Math.min(100, Math.max(0, Number(custom) || 0))
  const limit = run ? qualityLimit(run.weights, mode, rule, percent) : 0
  const extra = useMemo(() => {
    if (!run) return null
    const data = fixedFields(run, mode, limit)
    if (!comparison) return data
    const { model, pairs } = comparison
    const paired = ['Addis residual (paired)', model.options.site + ' residual (paired)']
    for (const [id, values] of pairs) data.rows[id].push(values[mode].addis, values[mode].local)
    return { ...data, fields: [...data.fields, ...paired],
      field_units: { ...data.field_units, [paired[0]]: 'share', [paired[1]]: 'share' } }
  }, [run, mode, limit, comparison])
  const follow = (on: boolean) => {
    const next = followWeights(on, rule, kept, mode)
    setRule(next.rule)
    setKept(next.kept)
  }
  const reset = () => { setWeight(modes[0]); setRule(rules[0]); setCustom('10'); setKept('') }
  const codes = useMemo(() => run ? [...new Set([...run.byId.keys()].map(id => id.slice(0, 4)))].sort() : [], [run])
  return { run, extra, codes, mode, modes, weight, setWeight, rule, rules, setRule, limit, percent, setCustom, follow, reset, loading, error,
    temporalRun, setTemporalRun, experiment, setExperiment, comparison, setComparison, revision: source.revision, expected, setExpected, index: source.index,
    bundles: source.files.map((f, i) => (i + 1) + ' · ' + (f === 'local' ? 'Local bundle' : f.name)),
    choose: (index: number) => { setTemporalRun(null); setExperiment(null); setComparison(null); setSource(prev => ({ ...prev, index, revision: prev.revision + 1 })) },
    load: (next: File, add = false) => { setTemporalRun(null); setExperiment(null); setComparison(null); setSource(prev => ({
      files: add ? [...prev.files, next] : [next], index: add ? prev.files.length : 0, revision: prev.revision + 1 })) },
    // one file at a time stays loaded, so unloading the active one opens its neighbour
    unload: () => { setTemporalRun(null); setExperiment(null); setComparison(null); setSource(prev => {
      const files = prev.files.filter((_, i) => i !== prev.index)
      return { files, index: Math.max(0, Math.min(prev.index, files.length - 1)), revision: prev.revision + 1 }
    }) },
    close: () => { setTemporalRun(null); setExperiment(null); setComparison(null); setSource(prev => ({ files: [], index: 0, revision: prev.revision + 1 })) } }
}

export const FixedPmfContext = createContext<ReturnType<typeof useFixedSession> | null>(null)
export function useFixedPmf() {
  const session = useContext(FixedPmfContext)
  if (!session) throw Error('The PMF session requires the gallery')
  return session
}

export function useProjectedRows(rows: FilterRow[]) {
  const { run } = useFixedPmf()
  return useMemo(() => rows.flatMap(row => {
    const sample = run?.byId.get(baseFilterId(row.id))
    return sample && sample.id.startsWith(row.code + '-') ? [{ row, sample }] : []
  }).sort((a, b) => a.row.date.localeCompare(b.row.date) || a.row.id.localeCompare(b.row.id)), [run, rows])
}
