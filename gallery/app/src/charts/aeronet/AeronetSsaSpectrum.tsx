import { useMemo } from 'react'
import * as d3 from 'd3'
import { ChartFrame, Empty } from '@/components/ChartFrame'
import { SweepPlot, type SweepSeries } from '@/components/SweepPlot'
import { fmt, meanSe } from '@/lib/stats'
import { INK } from '@/lib/theme'
import { SSA_BY_WAVELENGTH } from '@/lib/aeronet'
import type { FilterRow, MetaFile } from '@/lib/types'
import { colouring, num } from './shared'
import { Legend, useLegend } from '@/components/Legend'
import { fitInner, useFitHeight } from '@/lib/chartFit'

const WAVELENGTHS = SSA_BY_WAVELENGTH.map(([w]) => w)

/**
 * The single-scattering albedo's spectral shape: mean SSA (± standard error) at 440, 675, 870 and 1020 nm
 * over the filter windows with an inversion, one line per season (one site) or per site.
 */
export function AeronetSsaSpectrum({ rows, meta }: { rows: FilterRow[]; meta: MetaFile }) {
  const fit = useFitHeight()
  const legend = useLegend()
  const col = useMemo(() => colouring(rows, meta), [rows, meta])
  const lines = useMemo(() => {
    const withSsa = rows.filter((r) => num(r[SSA_BY_WAVELENGTH[0][1]]))
    return col.order(withSsa).map((k) => {
      const mine = withSsa.filter((r) => col.key(r) === k)
      return { k, n: mine.length, pts: SSA_BY_WAVELENGTH.map(([w, f]) => ({ w, ...meanSe(mine.map((r) => r[f] as number | null)) })) }
    }).filter((l) => l.n >= 3)
  }, [rows, col])

  const lo = d3.min(lines, (l) => d3.min(l.pts, (p) => (p.mean ?? 1) - (p.se ?? 0))) ?? 0.8
  const hi = d3.max(lines, (l) => d3.max(l.pts, (p) => (p.mean ?? 0) + (p.se ?? 0))) ?? 1
  const yDomain = d3.scaleLinear().domain([Math.max(0.5, lo - 0.01), Math.min(1, hi + 0.01)]).nice().domain() as [number, number]
  const series: SweepSeries[] = lines.filter(l => legend.show(col.label(l.k))).map(l => ({
    id: l.k, label: col.label(l.k), group: col.label(l.k), color: col.color(l.k),
    site: col.by === 'site' ? l.k : undefined, season: col.by === 'season' ? l.k : undefined,
    interval: 'whisker', gaps: true, marks: true, r: 4, width: 2,
    points: l.pts.map(p => ({
      x: p.w, y: p.mean, lo: p.mean !== null && p.se !== null ? p.mean - p.se : null,
      hi: p.mean !== null && p.se !== null ? p.mean + p.se : null,
      tip: [col.label(l.k), `SSA ${p.w} nm: ${fmt(p.mean, 3)} ± ${fmt(p.se, 3)} (SE)`, `${p.n} filter windows`],
    })),
  }))

  return (
    <ChartFrame id="aeronet-ssa-spectrum" title={`SSA spectral shape — by ${col.by}`}
      subtitle={`Mean single-scattering albedo at 440, 675, 870 and 1020 nm from almucantar inversions. Each line summarises one ${col.by} with at least 3 filter windows. Whiskers show ±1 standard error of the window means. Decreasing SSA with wavelength can occur in fine aerosol containing black carbon. Increasing SSA can occur in dust that absorbs more strongly in the blue. Source attribution requires additional evidence.`}
      provenance="notebooks/analysis/surface_columnar_linkage.ipynb section 8 (c) and surface_columnar_figures: SSA spectral shape by season">
      <div className="chart-wrap">
        {series.length === 0 ? <Empty>{lines.length
          ? `Select a ${col.by} in the legend to show its spectrum.`
          : `No ${col.by} in view has 3 filter windows with an inversion.`}</Empty> : (
          <div style={{ maxWidth: 634, marginInline: 'auto' }}>
            <SweepPlot series={series} dim={legend.dim} xDomain={[400, 1060]} yDomain={yDomain} height={(fitInner(fit, 58, 140) ?? 280) + 58}
              xLabel="Wavelength (nm)" yLabel="Single-scattering albedo"
              background={({ x, ih }) => WAVELENGTHS.map(w => {
                const at = (x as d3.ScaleLinear<number, number>)(w)
                return <line key={w} x1={at} x2={at} y1={0} y2={ih} stroke={INK.grid} />
              })} />
          </div>
        )}
        <Legend {...legend.props} items={lines.map((l) => {
          const a = l.pts[0].mean, b = l.pts[l.pts.length - 1].mean
          return { label: col.label(l.k), color: col.color(l.k), shape: 'line' as const, detail: `n = ${l.n}${a !== null && b !== null ? ` · 1020 − 440: ${b - a >= 0 ? '+' : ''}${fmt(b - a, 3)}` : ''}` }
        })} />
      </div>
    </ChartFrame>
  )
}
