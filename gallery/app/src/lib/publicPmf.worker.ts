/** Scores the public scans, or refits them once. The caller ends the worker, which frees its memory. */
import { identifyRun } from './fixedPmf'
import { buildPublicRun, type PublishedRow, type RawScan } from './publicPmf'
import { fitFive, type FitTask } from './pmf5/solver'
import wasmUrl from './pmf5/pmf5.wasm?url'

export type Message = { scans: RawScan[]; published: PublishedRow[] } | { task: FitTask }

self.onmessage = async ({ data }: MessageEvent<Message>) => {
  try {
    if ('task' in data) {
      const response = await fetch(wasmUrl)
      if (!response.ok) throw Error('The PMF solver could not be loaded (HTTP ' + response.status + ').')
      self.postMessage({ result: await fitFive(await response.arrayBuffer(), data.task) })
      return
    }
    const run = buildPublicRun(data.scans, data.published, share => self.postMessage({ share }))
    // The identity covers the model, so the maps and scans travel beside it.
    self.postMessage({ result: { ...run, ...await identifyRun(run) } })
  } catch (error) {
    self.postMessage({ error: error instanceof Error ? error.message : 'The public scans could not be scored.' })
  }
}
