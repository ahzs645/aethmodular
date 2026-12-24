import { createContext, useContext, useMemo, useState, type ReactNode } from 'react'
import { SAMPLING_GROUPS, type SamplingChoice } from '@/lib/availability'
import { Segmented } from '@/components/Controls'
import { COMPARISONS } from '@/lib/siteCards'
import type { DashFilters } from './DashHeader'

export function SamplingPicker({ sampling }: { sampling: SamplingChoice }) {
  const { value, set, groups, cutoff } = sampling
  return <Segmented options={SAMPLING_GROUPS} value={value} onChange={set}
    optionLabel={v => `${v} ${groups[v].size}`}
    optionTitle={v => v === 'All' ? 'All sites in the inventory, including sites without filters'
      : v === 'Recent' ? `Last sample on or after ${cutoff}` : `Last sample before ${cutoff}`} />
}

export function ComparisonPicker({ filters }: { filters: DashFilters }) {
  return <Segmented label="Filters" options={filters.state.hipsView ? COMPARISONS : COMPARISONS.slice(0, 2)}
    value={filters.compare} onChange={filters.setComparison}
    optionTitle={v => v === 'Available' ? 'Use all available filters for each measurement'
      : v === 'Matched' ? 'Use the same filters with PM₂.₅ mass, FTIR EC and HIPS BC throughout the dashboard'
      : 'Use matched filters with a linearised HIPS BC value throughout the dashboard'} />
}

export function SamplingNote({ sampling }: { sampling: SamplingChoice }) {
  const { groups, newest, cutoff } = sampling
  return <div className="sampling-note">
    Recent sites have a sample from {cutoff} through {newest}, the latest two years in this release.
    Earlier sites last sampled before that window. Both keep their full history under your filters.
    These dates describe sample availability. Operating status is unknown.
    {groups.Undated.size > 0 && <> Only All includes sites without dated samples ({[...groups.Undated].join(', ')}).</>}
  </div>
}

// Link the first card tile to the sheet's maps. Turning a page only highlights sites.
// Keep this transient state out of DashboardPage so playback never redraws the rest of a sheet.
interface LinkedSites {
  sampling: SamplingChoice | null
  filters: DashFilters | null
  source: string
  group: string[]
  setGroup: (codes: string[]) => void
  hovered: string | null
  hover: (code: string | null) => void
}
const Linked = createContext<LinkedSites | null>(null)
export const useLinkedSites = () => useContext(Linked)

export function LinkedSitesProvider({ filters, source, children }: {
  filters: DashFilters | null; source: string; children: ReactNode
}) {
  const [group, setGroup] = useState<string[]>([])
  const [hovered, hover] = useState<string | null>(null)
  const value = useMemo(() => ({ sampling: filters?.sampling ?? null, filters, source, group, setGroup, hovered, hover }), [filters, source, group, hovered])
  return <Linked.Provider value={value}>{children}</Linked.Provider>
}
