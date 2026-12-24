import { loadBinary, loadJson } from './data'
import type { IdentifiedRun } from './fixedPmf'
import type { FitResult } from './pmf5/solver'
import { assembleReplay, refitTasks, type PublicRun, type PublishedRow, type RawScan } from './publicPmf'
import type { Message } from './publicPmf.worker'
import { publicScans } from './publicScans'
import { decodeTrace, loadNativeSite, loadSpartanIndex, loadSpartanSite } from './spartan'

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

/** One dropped request among 290 should not cost the page. A failed load leaves the cache, so asking again is a new try. */
const loadScan = async (file: string) => {
  try { return await loadBinary(file) } catch {
    await new Promise(resolve => setTimeout(resolve, 500))
    return loadBinary(file)
  }
}

const loadPublished = () => loadJson<{ rows: PublishedRow[] }>('pmf.json').then(d => d.rows)

/** Read every public Addis scan and score it with the published shapes. */
export async function loadPublicRun(update: (message: string) => void, signal: AbortSignal): Promise<IdentifiedPublicRun> {
  update('Reading the public Addis scans…')
  const [index, published] = await Promise.all([loadSpartanIndex(), loadPublished()])
  const site = index.sites.find(s => s.code === 'ETAD')
  if (!site) throw Error('This gallery has no Addis scans.')
  const [native, filters] = await Promise.all([loadNativeSite(site), loadSpartanSite(site)])
  const files = publicScans(native, filters.rows), scans: RawScan[] = Array(files.length)
  let next = 0, done = 0
  // A few requests at a time, so the page's own data is not queued behind 290 spectra.
  await Promise.all(Array.from({ length: 12 }, async () => {
    while (next < files.length && !signal.aborted) {
      const i = next++, { file, trace, ...scan } = files[i]
      scans[i] = { ...scan, y: decodeTrace(await loadScan(file), trace) }
      if (++done % 10 === 0) update('Reading the public Addis scans · ' + done + ' of ' + files.length)
    }
  }))
  update('Fitting the baselines…')
  return work<IdentifiedPublicRun>({ scans, published }, signal, share => update('Fitting the baselines · ' + Math.round(100 * share) + '%'))
}

/** The three saved recipes, refitted side by side. Resolves to the replay a private study file would carry. */
export async function refitPublic(run: IdentifiedPublicRun, signal: AbortSignal): Promise<string> {
  const published = await loadPublished()
  const results = await Promise.all(refitTasks(run, published).map(task => work<FitResult>({ task }, signal)))
  return JSON.stringify(assembleReplay(run, published, results))
}
