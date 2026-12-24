import { useCallback, useEffect, useRef, useState } from 'react'
import { useExport } from './data'
import { useFixedPmf } from './fixedPmfSession'
import { defaults, type Experiment, type NetworkOptions } from './networkPmf'
import { runNetwork } from './networkWorkers'
import type { NonPm25 } from './nonPm25'

/**
 * The network experiment of the open study: the held-out rule's PM10 list, the run in progress and its result (kept in
 * the PMF session, so the landing page and the heatmap share one). With `restore` the study's bundled libraries are
 * scored when nothing is loaded yet; training only ever starts from a button.
 */
export function useNetworkRun(restore: boolean) {
  const { run, experiment, setExperiment } = useFixedPmf()
  const exclusions = useExport<NonPm25>(run ? 'non_pm25_filters.json' : null, f => !f?.ids ? 'Missing PM10 flags' : null)
  const controller = useRef<AbortController | null>(null)
  const [status, setStatus] = useState('')
  const [failure, setFailure] = useState('')
  const ids = exclusions.data?.ids
  const start = useCallback(async (options: NetworkOptions, file?: File | string): Promise<Experiment | null> => {
    if (!run || !ids) return null
    controller.current?.abort()
    const work = new AbortController()
    controller.current = work
    setFailure('')
    try {
      const result = await runNetwork(run, ids, options, work.signal, setStatus, file)
      if (work.signal.aborted) return null
      setExperiment(result)
      return result
    } catch (e) {
      if (!work.signal.aborted) setFailure(e instanceof Error ? e.message : 'Network comparison failed.')
      return null
    } finally {
      if (!work.signal.aborted) setStatus('')
    }
  }, [run, ids, setExperiment])
  const cancel = () => { controller.current?.abort(); setStatus('') }
  useEffect(() => {
    setFailure('')
    setStatus('')
    if (restore && run?.networkModel && ids && !experiment) void start(defaults, run.networkModel)
    return () => controller.current?.abort()
    // A new file can restore its own libraries. Editing controls must never launch a fit.
  }, [run, ids, restore])  // eslint-disable-line react-hooks/exhaustive-deps
  return { run, experiment, excluded: ids, loading: exclusions.loading, error: exclusions.error, status, failure, start, cancel }
}
