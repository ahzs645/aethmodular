import { openProfiles, windowProfiles, asOptions, finishTemporal, schedule, testBlocks, type TimingSettings, type Pair } from './temporalPmf'
import type { IdentifiedRun } from './fixedPmf'
import { fingerprint, openNetwork, planNetwork, saveNetwork, type Experiment, type Job, type TestSet, type NetworkOptions, type Result, type Plan } from './networkPmf'

/** Keep the test set once per worker. Only training spectra for the assigned site travel with a job. */
export async function runNetwork(run: IdentifiedRun, nonPm25: Readonly<Record<string, string>>, requested: NetworkOptions,
  signal: AbortSignal, progress: (status: string) => void, file?: File | string): Promise<Experiment> {
  progress(file ? 'Checking private model…' : 'Preparing held-out filters…')
  if (file instanceof File && file.size > 12 * 1024 * 1024) throw Error('The network model exceeds 12 MiB.')
  const loaded = file ? await openNetwork(run, nonPm25, typeof file === 'string' ? file : await file.text()) : null
  const plan = loaded?.plan ?? planNetwork(run, requested, nonPm25)
  const options = loaded?.model.options ?? requested
  const input = loaded?.model.input ?? await fingerprint(run, plan)
  signal.throwIfAborted()
  const { splits, errors } = plan
  const tests = splits.map(s => s.test)
  const results = await distribute(splits.length, signal, i => ({
    job: { options, source: loaded ? { site: splits[i].site, train: [], test: [] } : splits[i], saved: loaded?.model.libraries[i] },
  }), (done, size) => progress((loaded ? 'Scoring' : 'Fitting') + ' · ' + done + ' of ' + size + ' sites'), { errors, tests })
  const model = loaded?.model ?? await saveNetwork(plan, options, input, results)
  return { plan, model, results }
}

export async function runTemporal(plan: Plan, input: string, pairs: Pair[], options: TimingSettings,
  signal: AbortSignal, progress: (message: string) => void, grid: Float64Array, file?: File) {
  if (file) progress('Checking saved profiles…')
  const saved = file && await openProfiles(file, plan, grid, input, pairs)
  options = saved?.options ?? options
  const calendar = schedule(plan, options, pairs)
  const results = await distribute(calendar.tasks.length, signal, i => {
    const task = calendar.tasks[i]
    return { job: { source: saved ? { site: task.source.site, train: [], test: [] } : task.source,
        saved: saved?.fits[i].library, options: asOptions(options) },
      batch: { errors: plan.errors, tests: testBlocks(task, calendar) } }
  }, (done, size) => progress((saved ? 'Scoring · ' : 'Validating · ') + done + ' of ' + size + ' fits'))
  const summary = await finishTemporal(plan, options, input, calendar, results)
  const profiles = saved ?? windowProfiles(plan, grid, input, options, calendar, results.map(r => r.library))
  return { ...summary, profiles }
}

async function distribute(size: number, signal: AbortSignal, task: (index: number) => { job: Job; batch?: TestSet },
  progress: (done: number, size: number) => void, shared?: TestSet) {
  if (!size) throw Error('No period has enough earlier filters. Try more history, a later test or fewer factors.')
  signal.throwIfAborted()
  const results: Result[] = []
  const pool = new Set<Worker>()
  let next = 0, done = 0
  const report = () => progress(done, size)
  report()
  try {
    await new Promise<void>((resolve, reject) => {
      signal.addEventListener('abort', () => reject(signal.reason), { once: true })
      // Leave two cores for the page and the rest of the computer.
      const count = Math.max(1, Math.min(size, 8, (navigator.hardwareConcurrency || 4) - 2))
      for (let t = 0; t < count; t++) {
        const worker = new Worker(new URL('./networkPmf.worker.ts', import.meta.url), { type: 'module' })
        pool.add(worker)
        worker.onerror = () => reject(Error('The network worker failed.'))
        worker.onmessageerror = () => reject(Error('Could not read the network result.'))
        if (shared) worker.postMessage(shared)
        const send = () => {
          if (next >= size) return
          const i = next++
          const { job, batch } = task(i)
          worker.onmessage = ({ data }: MessageEvent<Result>) => {
            results[i] = data
            done++
            report()
            if (done === size) resolve()
            else send()
          }
          if (batch) worker.postMessage(batch)
          worker.postMessage(job)
        }
        send()
      }
    })
  } finally {
    pool.forEach(w => w.terminate())
  }
  return results
}
