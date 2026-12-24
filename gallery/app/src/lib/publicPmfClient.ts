import { loadBinary, loadJson } from './data'
import { baseFilterId } from './filterId'
import type { IdentifiedRun } from './fixedPmf'
import type { FitResult } from './pmf5/solver'
import { assembleReplay, refitTasks, type buildPublicSite, type PublicRun, type PublishedRow } from './publicPmf'
import type { Message, SiteFiles } from './publicPmf.worker'
import { loadNativeSite, loadSpartanIndex, loadSpartanSite, type SpartanSite } from './spartan'

export type IdentifiedPublicRun = PublicRun & IdentifiedRun
export const isPublic = (run: IdentifiedRun | null | undefined): run is IdentifiedPublicRun => !!run && 'blankScans' in run

function work<T>(message: Message, signal: AbortSignal, onShare?: (share: number) => void) {
  return new Promise<T>((resolve, reject) => {
    if (signal.aborted) { reject(Error('Cancelled')); return }
    const worker = new Worker(new URL('./publicPmf.worker.ts', import.meta.url), { type: 'module' })
    const end = () => { worker.terminate(); signal.removeEventListener('abort', cancel) }
    const cancel = () => { end(); reject(Error('Cancelled')) }
    signal.addEventListener('abort', cancel)
    worker.onmessage = ({ data }) => {
      if (data.share !== undefined) { onShare?.(data.share); return }
      end()
      if (data.error) reject(Error(data.error))
      else resolve(data.result)
    }
    worker.onerror = () => { end(); reject(Error('The PMF worker failed to start.')) }
    worker.postMessage(message)
  })
}

/** One dropped request should not cost the page. A failed load leaves the cache, so asking again is a new try. */
const twice = async <T,>(load: () => Promise<T>) => {
  try { return await load() } catch {
    await new Promise(resolve => setTimeout(resolve, 500))
    return load()
  }
}

const loadPublished = () => loadJson<{ rows: PublishedRow[] }>('pmf.json').then(d => d.rows)

async function loadFiles(site: SpartanSite): Promise<SiteFiles> {
  const [native, { rows }, pack] = await Promise.all([twice(() => loadNativeSite(site)), twice(() => loadSpartanSite(site)), twice(() => loadBinary(site.scans!))])
  return { native, rows, pack }
}

/** Score the public Addis scans with the published shapes and, with `all`, those of every other site too. */
export async function loadPublicRun(update: (message: string) => void, signal: AbortSignal, all = false): Promise<IdentifiedPublicRun> {
  update('Reading the public Addis scans…')
  const [index, published] = await Promise.all([loadSpartanIndex(), loadPublished()])
  const sites = index.sites.filter(s => s.scans), addis = sites.find(s => s.code === 'ETAD')
  if (!addis) throw Error('This gallery has no Addis scans.')
  const site = await loadFiles(addis)
  update('Fitting the baselines…')
  const run = await work<IdentifiedPublicRun>({ site, published }, signal, share => update('Fitting the baselines · ' + Math.round(100 * share) + '%'))
  if (!all) return run
  const { grid, profiles, errors, k } = run, others = sites.filter(s => s !== addis)
  const results: ReturnType<typeof buildPublicSite>[] = Array(others.length)
  let next = 0, done = 0
  const report = () => update('Preparing the other sites · ' + done + ' of ' + others.length)
  report()
  await Promise.all(Array.from({ length: Math.max(1, Math.min(4, (navigator.hardwareConcurrency || 2) - 1)) }, async () => {
    while (next < others.length) {
      const i = next++
      results[i] = await work({ site: await loadFiles(others[i]), model: { grid, profiles, errors, k } }, signal)
      done++
      report()
    }
  }))
  const byId = new Map(run.byId)
  for (const s of results.flatMap(r => r.samples)) byId.set(baseFilterId(s.id), s)
  return { ...run, byId, pretoria: results.find(r => r.pretoria)?.pretoria }
}

/** The three saved recipes, refitted side by side. Resolves to the replay a private study file would carry. */
export async function refitPublic(run: IdentifiedPublicRun, signal: AbortSignal): Promise<string> {
  const published = await loadPublished()
  const results = await Promise.all(refitTasks(run, published).map(task => work<FitResult>({ task }, signal)))
  return JSON.stringify(assembleReplay(run, published, results))
}
