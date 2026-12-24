import { compareSite, readModel, trainSite, type Settings, type FitTask, type fitShapes } from './sitePmf'
import type { IdentifiedRun } from './fixedPmf'

// The parent worker owns its children, so cancelling a fit stops all starts.
function startFit(task: FitTask, tick: (step: number) => void) {
  return new Promise<ReturnType<typeof fitShapes>>((resolve, reject) => {
    const worker = new Worker(new URL('./sitePmfStart.worker.ts', import.meta.url), { type: 'module' })
    worker.onmessage = ({ data }) => {
      if (data.step !== undefined) { tick(data.step); return }
      worker.terminate()
      if (data.error) reject(Error(data.error))
      else resolve(data.result)
    }
    worker.onerror = () => { worker.terminate(); reject(Error('A fit worker could not start. Try a single start.')) }
    worker.postMessage(task)
  })
}

self.onmessage = async ({ data }: MessageEvent<{ run: IdentifiedRun; options: Settings; file?: File }>) => {
  const { run, options, file } = data
  const start = performance.now()
  try {
    if (file && file.size > 4 * 1024 * 1024) throw Error('Model exceeds 4 MiB.')
    const parallel = options.starts === '3' && navigator.hardwareConcurrency >= 4 && typeof Worker === 'function'
    const model = file ? await readModel(run, await file.text()) :
      await trainSite(run, options, message => self.postMessage({ message }), parallel ? startFit : undefined)
    self.postMessage({ message: 'Comparing both libraries across the network…' })
    const pairs = compareSite(run, model)
    self.postMessage({ result: { model, pairs, elapsed: performance.now() - start } })
  } catch (error) {
    self.postMessage({ error: error instanceof Error ? error.message : 'The site fit failed.' })
  }
}
