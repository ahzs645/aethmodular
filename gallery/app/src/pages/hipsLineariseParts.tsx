import type { ReactNode } from 'react'
import { Segmented } from '@/components/Controls'
import { SidebarControls } from '@/lib/pageSidebar'
import { RESEARCH_SERIES } from '@/lib/palettes'
import { useSearchParam } from '@/lib/url'

/**
 * The pieces the "Linearising HIPS at Addis" page's charts share (pages/HipsLinearisePage.tsx, pages/HipsDecimals.tsx, pages/HipsCaveats.tsx):
 * a row of headline numbers under a chart, and a plain table.
 */

/** the page's two series: HIPS as measured, and linearised */
export const MEASURED = RESEARCH_SERIES[1]
export const LINEAR = RESEARCH_SERIES[0]

/** the site statistic a chart is drawn for (URL `hl.stat`, shared by every chart that offers it) */
export const STATS = ['median_bc', 'mean_bc'] as const
export type Stat = (typeof STATS)[number]
export const STAT_NAME: Record<Stat, string> = { median_bc: 'Median', mean_bc: 'Mean' }
export const useStat = () => useSearchParam<Stat>('hl.stat', 'median_bc', STATS)

/** the statistic, in Page options: one setting for every chart drawn on a site's median or mean BC */
export function StatOptions() {
  const [stat, setStat] = useStat()
  return <SidebarControls title="Site statistic" charts={['hl-level', 'hl-decimals']}>
    <div role="group" aria-label="Site statistic"><Segmented value={stat} options={STATS} onChange={setStat} optionLabel={(o) => `${STAT_NAME[o]} BC`}
      title="The site statistic the level and decimals charts are drawn on. A mean leans on the darkest filters, where the ceiling matters most and the correction is least known, so it spreads further and loses more digits than a median." /></div>
  </SidebarControls>
}

/** a row of headline numbers under a chart */
export function Readouts({ items }: { items: { label: string; value: ReactNode; color?: string; sub?: string }[] }) {
  return <div className="readouts">
    {items.map((it) => <div key={it.label} className="stat-tile">
      <div className="stat-label">{it.label}</div>
      <div className="stat-value"><strong style={it.color ? { color: it.color } : undefined}>{it.value}</strong></div>
      {it.sub && <div className="stat-sub">{it.sub}</div>}
    </div>)}
  </div>
}

export { DataTable, type Column } from '@/components/DataTable'
