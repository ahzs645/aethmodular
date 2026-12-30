import { useEffect, useMemo } from 'react'
import { loadBinary, loadDerived, loadJson, useLoaded } from './data'
import { buildSpectra, flatMap, type Hourly, type Spectra } from './everyFilter'
import type { IdentifiedRun } from './fixedPmf'
import { patterns } from './fixedPmf'
import { useFixedPmf } from './fixedPmfSession'
import { siteScans } from './publicScans'
import { loadNativeSite, loadSpartanIndex, loadSpartanSite } from './spartan'

const loadParts = () => loadDerived('addis-every-filter', async () => {
  const site = (await loadSpartanIndex()).sites.find(s => s.code === 'ETAD' && s.scans)
  if (!site) throw Error('This gallery has no Addis scans.')
  const [native, { rows }, pack, hourly, weather] = await Promise.all([loadNativeSite(site), loadSpartanSite(site), loadBinary(site.scans!),
    loadJson<Hourly>('aethalometer/overview/hourly/ETAD.json'), loadJson<{ windows: Record<string, [string, ...unknown[]]> }>('weather/filters/ETAD.json')])
  return { rows, scans: siteScans(native, rows, pack), hourly, starts: Object.fromEntries(Object.entries(weather.windows).map(([id, w]) => [id, w[0]])) }
}, { plain: true })

export type AddisSpectra = Spectra & { map: ReturnType<typeof flatMap>; ids: Set<string> }
// the charts of the view share one build per set of scans
const built = new WeakMap<IdentifiedRun, AddisSpectra>()

/** Every public Addis filter with what was measured on it, built once in this browser. */
export function useAddisFilters() {
  const { run, ensure, loading, progress, error } = useFixedPmf()
  useEffect(ensure, [ensure])
  const parts = useLoaded('addis-every-filter', loadParts)
  const data = useMemo(() => {
    if (!run || !parts.data) return null
    const had = built.get(run)
    if (had) return had
    const { rows, scans, hourly, starts } = parts.data, spectra = buildSpectra(run, rows, scans, hourly, starts)
    if (spectra.filters.length < 40) return null
    const map = flatMap(spectra.filters.map(f => f.shape))
    map.turn(spectra.factors[patterns.indexOf('Wood Burning')], spectra.factors[patterns.indexOf('Sea Salt Mixed')])
    const next = { ...spectra, map, ids: new Set(spectra.filters.map(f => f.id)) }
    built.set(run, next)
    return next
  }, [run, parts.data])
  return { data, message: error || parts.error || (loading || !parts.data ? progress || 'Preparing the Addis scans…' : 'Needs the public Addis scans') }
}
