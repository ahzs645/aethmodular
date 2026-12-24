import type { TemporalRun } from './temporalPmf'
import type { Experiment } from './networkPmf'
import { baseFilterId } from './filterId'
import type { Comparison } from './sitePmf'
import type { FilterRow } from './types'
import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState } from 'react'
import { useSearchParam } from './url'
import { errorText, useLoaded } from './data'
import { isPublic, loadPublicRun, refitPublic } from './publicPmfClient'
import { fixedFields, followWeights, maxPackBytes, qualityLimit, qualityRules as rules, type IdentifiedRun } from './fixedPmf'

/** An optional local dev server can offer a bundle. Static builds start from the public scans or take a file pick. */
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
type Source = File | 'local' | 'public' | 'sites'
const sourceNames = { local: 'Local bundle', public: 'Public Addis scans', sites: 'Public scans, all sites' }
const sourceName = (f: Source) => typeof f === 'string' ? sourceNames[f] : f.name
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
  const [progress, setProgress] = useState('')
  const reading = useRef<AbortController | null>(null)
  // Settle an empty load on unload so no previous scan buffer is retained by the hook.
  const { data: scored, loading, error } = useLoaded(String(source.revision), async () => {
    reading.current?.abort()
    setProgress('')
    if (!file) return null
    if (file !== 'public' && file !== 'sites') return score(file === 'local' ? null : file)
    const work = reading.current = new AbortController()
    return loadPublicRun(message => { if (!work.signal.aborted) setProgress(message) }, work.signal, file === 'sites')
  })
  // The refits take a few seconds on every core, so they wait for a view that shows them.
  const [refitWanted, setRefitWanted] = useState(false)
  const [refit, setRefit] = useState<{ run: IdentifiedRun; replay?: string; error?: string } | null>(null)
  useEffect(() => {
    if (!refitWanted || !isPublic(scored)) return
    const abort = new AbortController()
    refitPublic(scored, abort.signal).then(replay => setRefit({ run: scored, replay }),
      e => { if (!abort.signal.aborted) setRefit({ run: scored, error: errorText(e) }) })
    return () => abort.abort()
  }, [scored, refitWanted])
  const settled = refit?.run === scored ? refit : null
  const run = useMemo(() => scored && settled?.replay ? { ...scored, replay: settled.replay } : scored, [scored, settled])
  const askRefit = useCallback(() => setRefitWanted(true), [])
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
  const [declined, setDeclined] = useState(false)
  const openPublic = useCallback((name: 'public' | 'sites') => {
    setDeclined(false); setTemporalRun(null); setExperiment(null); setComparison(null)
    setSource(prev => ({ files: [name], index: 0, revision: prev.revision + 1 }))
  }, [])
  /** Start from the public scans when a view needs spectra, unless a file is open or the reader unloaded them. */
  const ensure = useCallback(() => { if (!source.files.length && !declined) openPublic('public') }, [source.files.length, declined, openPublic])
  const open = file === 'public' || file === 'sites'
  return { ensure, openPublic, askRefit, isPublic: open, addisOnly: file === 'public', sourceName: file ? sourceName(file) : '', progress, refitting: open && refitWanted && !!scored && !settled, refitError: settled?.error ?? '',
    run, extra, codes, mode, modes, weight, setWeight, rule, rules, setRule, limit, percent, setCustom, follow, reset, loading, error,
    temporalRun, setTemporalRun, experiment, setExperiment, comparison, setComparison, revision: source.revision, expected, setExpected, index: source.index,
    bundles: source.files.map((f, i) => (i + 1) + ' · ' + sourceName(f)),
    choose: (index: number) => { setTemporalRun(null); setExperiment(null); setComparison(null); setSource(prev => ({ ...prev, index, revision: prev.revision + 1 })) },
    load: (next: File, add = false) => { setTemporalRun(null); setExperiment(null); setComparison(null); setSource(prev => ({
      files: add ? [...prev.files, next] : [next], index: add ? prev.files.length : 0, revision: prev.revision + 1 })) },
    // one file at a time stays loaded, so unloading the active one opens its neighbour
    unload: () => { setDeclined(true); setTemporalRun(null); setExperiment(null); setComparison(null); setSource(prev => {
      const files = prev.files.filter((_, i) => i !== prev.index)
      return { files, index: Math.max(0, Math.min(prev.index, files.length - 1)), revision: prev.revision + 1 }
    }) },
    close: () => { setDeclined(true); setTemporalRun(null); setExperiment(null); setComparison(null); setSource(prev => ({ files: [], index: 0, revision: prev.revision + 1 })) } }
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
