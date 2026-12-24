import type { ScaleLinear } from 'd3'
import type { Region as KitRegion } from '@ahzs645/graph-kit/react/SpectralRegions'
import { SpectralRegions as Fills } from '@ahzs645/graph-kit/react/SpectralRegions'
import { fitsWidth } from '@/lib/fitLabel'
import type { SpectralInterval } from '@/lib/spectra'
import { INK, SPECTRAL_REGION } from '@/lib/theme'

/** The kit's interval, with a short name for the plot and a mark for one the viewer added. */
export interface Region extends KitRegion, Pick<SpectralInterval, 'short' | 'custom'> {}

export const ANALOG_SELECTION_EXCLUDED: Region[] = [SPECTRAL_REGION.co2, SPECTRAL_REGION.aboveCH]
// the fill is read when drawn, so it follows the theme (lib/theme setInkTheme changes SPECTRAL_REGION in place)
const hatched = (r: Region): Region => ({ ...r, hatch: true, get fill() { return r.fill } })
export const OCT1_ALSO_EXCLUDED: Region[] = [hatched(SPECTRAL_REGION.ptfe), hatched(SPECTRAL_REGION.belowOct1)]

type Props = { x: ScaleLinear<number, number>; height: number; regions: readonly Region[] }

/** Chart bands and the viewer's own regions: the shared fills, then the names. With `gaps` only the band edges are drawn. */
export function SpectralRegions({ x, height, regions, gaps }: Props & { gaps?: boolean }) {
  return <>
    {!gaps && <Fills x={x} height={height} regions={regions.filter(r => !r.custom)} />}
    <RegionMarks x={x} height={height} regions={regions} gaps={gaps} />
  </>
}

/** Names, custom fills and gap edges, for a plot whose renderer already shades the chart's own bands. */
export function RegionMarks({ x, height, regions, gaps }: Props & { gaps?: boolean }) {
  const [hiWn, loWn] = x.domain() as [number, number]
  const shown = regions.filter((r) => r.hi > loWn && r.lo < hiWn)
  return <g pointerEvents="none" className="spectral-regions">
    {shown.map((r, i) => {
      const left = x(Math.min(r.hi, hiWn)), right = x(Math.max(r.lo, loWn))
      const width = right - left
      const name = r.short ?? r.label
      const label = name === SPECTRAL_REGION.ptfe.short && !fitsWidth(name, width - 2, 10) ? 'PTFE' : name
      const overlaps = shown.slice(i + 1).some(next => next.hi > r.lo && next.lo < r.hi)
      return <g key={i} data-region={r.custom ? 'custom' : 'chart'}>
        {gaps ? <path d={`M${left},0v${height}M${right},0v${height}`} stroke={INK.axis} strokeDasharray="3 3" />
          : r.custom && <rect x={left} width={width} height={height} fillOpacity={0.17} fill={r.fill} />}
        {r.custom && <rect x={left} width={width} height={3} fill={r.fill} />}
        {!overlaps && label && fitsWidth(label, width - 2, 10) && <text x={(left + right) / 2} y={r.custom ? 15 : 11} textAnchor="middle" fontSize={10} fill={INK.axis}>{label}</text>}
      </g>
    })}
  </g>
}
