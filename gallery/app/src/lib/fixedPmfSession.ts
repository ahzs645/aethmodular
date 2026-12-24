import { baseFilterId } from './filterId'
import type { FilterRow } from './types'
import { createContext, useContext, useMemo, useState } from 'react'
import { useSearchParam } from './url'
import { useLoaded } from './data'
import { fixedFields, maxPackBytes, type FixedRun } from './fixedPmf'

/** An optional local dev server can offer a bundle. Static builds only accept a file pick. */
declare const __LOCAL_PMF__: boolean

async function score(file: File | null): Promise<FixedRun> {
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
const rules = ['Reference', 'Own limit', 'Custom'] as const
export function useFixedSession() {
  const [source, setSource] = useState<{ file: File | 'local' | null; revision: number }>({
    file: import.meta.env.DEV && __LOCAL_PMF__ ? 'local' : null, revision: 0,
  })
  const [weight, setWeight] = useSearchParam<typeof modes[number]>('fixed.weights', modes[0], modes)
  const [rule, setRule] = useSearchParam<typeof rules[number]>('fixed.limit', rules[0], rules)
  const [custom, setCustom] = useSearchParam<string>('fixed.percent', '10')
  // Settle an empty load on unload so no previous scan buffer is retained by the hook.
  const { data: run, loading, error } = useLoaded(String(source.revision), async () =>
    source.file === null ? null : score(source.file === 'local' ? null : source.file))
  const mode = modes.indexOf(weight)
  const percent = Math.min(100, Math.max(0, Number(custom) || 0))
  const limit = rule === 'Custom' ? percent / 100 : run?.weights[rule === 'Reference' ? 0 : mode].limit ?? 0
  const extra = useMemo(() => run && fixedFields(run, mode, limit), [run, mode, limit])
  const codes = useMemo(() => run ? [...new Set([...run.byId.keys()].map(id => id.slice(0, 4)))].sort() : [], [run])
  return { run, extra, codes, mode, modes, weight, setWeight, rule, rules, setRule, limit, percent, setCustom, loading, error,
    load: (next: File) => setSource(prev => ({ file: next, revision: prev.revision + 1 })),
    close: () => setSource(prev => ({ file: null, revision: prev.revision + 1 })) }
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
