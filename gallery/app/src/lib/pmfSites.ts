import { useCallback, useMemo } from 'react'
import { useExport } from './data'

export type PmfSite = { code: string; name: string; lat: number; lon: number }
/** 'Pretoria, South Africa' → 'Pretoria' */
export const shortSite = (name: string) => name.split(',')[0]

/**
 * One name per site on every PMF view: the network index's (the gallery's own four sites use the same words), with or
 * without the site in Samples. The code stands in while the index loads.
 */
export function usePmfSites() {
  const index = useExport<{ sites: PmfSite[] }>('spartan_network/index.json')
  const sites = useMemo(() => new Map(index.data?.sites.map(s => [s.code, s])), [index.data])
  const name = useCallback((code: string) => shortSite(sites.get(code)?.name ?? code), [sites])
  const label = useCallback((code: string) => name(code) === code ? code : code + ' · ' + name(code), [name])
  return { sites, name, label, loading: index.loading, error: index.error }
}
