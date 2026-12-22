import { chemNode } from '@/lib/format'
import type { ReactNode } from 'react'
import { loadJson, useDerived } from '@/lib/data'
import { useExportSites } from '@/lib/exportSites'
import { networkColor } from '@/lib/networks'
import { siteCodeColor, siteColor } from '@/lib/siteColours'
import { INK } from '@/lib/theme'

interface SiteMap { sites: { name: string; code: string }[] }

// Some exports omit spaces inside names, e.g. "PuertoRico".
const alias = (name: string) => name.replace(/\s+/g, '')

// Tables may contain a code, the short chart name, or the full name from a meeting export.
// Keep the network palette order independent of table sorting and the current filter.
async function tableSites() {
  const networks = await Promise.all(['spartan', 'improve'].map(key => loadJson<SiteMap>(key + '_map.json')))
  const aliases = new Map<string, { code: string; color: string }>()
  networks.flatMap(n => n.sites).forEach((s, i) => {
    const site = { code: s.code, color: networkColor(i) }
    aliases.set(s.code, site)
    if (!aliases.has(alias(s.name))) aliases.set(alias(s.name), site)
  })
  return aliases
}

export function SiteDot({ site, color }: { site?: string; color?: string }) {
  const sites = useExportSites()
  const direct = color || siteCodeColor({ sites }, site, '') || siteColor({ sites }, site, '')
  const { data } = useDerived(!direct && site ? 'table-site-aliases' : null, tableSites)
  const match = site && data?.get(alias(site))
  const fill = direct || (match && siteCodeColor({ sites }, match.code, match.color))
  if (!fill && !site) return null
  return <span className="table-site-dot" aria-hidden="true" style={{ backgroundColor: fill || INK.muted }} />
}

/** Only a site column gets a dot. Counts and model names get none; text is read through chemText. */
export function tableCell(column: ReactNode, value: ReactNode) {
  if (typeof column !== 'string' || !/^(?:(?:paper|archived) )?site$/i.test(column) || typeof value !== 'string' || !value || value === '—') return chemNode(value) as ReactNode
  // The historical Addis tables distinguish the ETAD instrument at Jacros from Central.
  const site = value === 'Jacros' && column !== 'Site' ? 'ETAD' : value
  return <><SiteDot site={site} />{value}</>
}
