/** Scores the public scans of one site, or refits Addis once. The caller ends the worker, which frees its memory. */
import { identifyRun } from './fixedPmf'
import { buildPublicRun, buildPublicSite, type Model, type PublishedRow } from './publicPmf'
import { fitFive, type FitTask } from './pmf5/solver'
import wasmUrl from './pmf5/pmf5.wasm?url'
import { siteScans } from './publicScans'
import type { NativeSite } from './spartan'
import type { FilterRow } from './types'

export interface SiteFiles { native: NativeSite; rows: FilterRow[]; pack: ArrayBuffer }
/** Addis carries the published amounts, which give the shapes. The other sites take the model those shapes made. */
export type Message = { site: SiteFiles; published: PublishedRow[] } | { site: SiteFiles; model: Model } | { task: FitTask }

self.onmessage = async ({ data }: MessageEvent<Message>) => {
  try {
    if ('task' in data) {
      const response = await fetch(wasmUrl)
      if (!response.ok) throw Error('The PMF solver could not be loaded (HTTP ' + response.status + ').')
      self.postMessage({ result: await fitFive(await response.arrayBuffer(), data.task) })
      return
    }
    const { native, rows, pack } = data.site, scans = siteScans(native, rows, pack)
    if ('model' in data) {
      self.postMessage({ result: buildPublicSite(data.model, scans) })
      return
    }
    const run = buildPublicRun(scans, data.published, share => self.postMessage({ share }))
    // The identity covers the model, so the maps and scans travel beside it.
    self.postMessage({ result: { ...run, ...await identifyRun(run) } })
  } catch (error) {
    self.postMessage({ error: error instanceof Error ? error.message : 'The public scans could not be scored.' })
  }
}
