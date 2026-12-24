import type { IdentifiedRun } from './fixedPmf'
import { fingerprint, openNetwork, planNetwork, saveNetwork, type Experiment, type NetworkOptions, type Result } from './networkPmf'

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
  const results: Result[] = []
  const pool = new Set<Worker>()
  let next = 0, done = 0
  const report = () => progress((loaded ? 'Scoring' : 'Fitting') + ' · ' + done + ' of ' + splits.length + ' sites')
  report()
  try {
    await new Promise<void>((resolve, reject) => {
      signal.addEventListener('abort', () => reject(signal.reason), { once: true })
      const count = Math.max(1, Math.min(splits.length, 4, (navigator.hardwareConcurrency || 2) - 1))
      for (let t = 0; t < count; t++) {
        const worker = new Worker(new URL('./networkPmf.worker.ts', import.meta.url), { type: 'module' })
        pool.add(worker)
        worker.onerror = () => reject(Error('The network worker failed.'))
        worker.onmessageerror = () => reject(Error('Could not read the network result.'))
        worker.postMessage({ errors, tests })
        const send = () => {
          if (next >= splits.length) return
          const i = next++
          const source = splits[i]
          worker.onmessage = ({ data }: MessageEvent<Result>) => {
            results[i] = data
            done++
            report()
            if (done === splits.length) resolve()
            else send()
          }
          worker.postMessage({ options, source: loaded ? { site: source.site, train: [], test: [] } : source,
            saved: loaded?.model.libraries[i] })
        }
        send()
      }
    })
  } finally {
    pool.forEach(w => w.terminate())
  }
  const model = loaded?.model ?? await saveNetwork(plan, options, input, results)
  return { plan, model, results }
}
