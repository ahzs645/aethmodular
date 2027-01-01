import { useMemo, useRef } from 'react'
import { robustDomain } from '@/lib/axes'
import * as d3 from 'd3'
import { ChartFrame, Empty, Note } from '@/components/ChartFrame'
import { useChartOptions } from '@/lib/chartOptions'
import { XAxis } from '@/components/Axes'
import { useDimensions } from '@/hooks/useGalleryData'
import { kde } from '@/lib/stats'
import { INK, FONT, withUnit } from '@/lib/theme'
import type { FilterRow, MetaFile } from '@/lib/types'
import { useFrameHeight } from '@/lib/chartFit'
import { useColourScheme } from '@/lib/colourSchemes'
import { ExcludedNote } from '@/lib/markedRows'
import { seasonColor, siteColor } from '@/lib/siteColours'
import { clipText, labelGutter } from '@/lib/fitLabel'

/** the fewest filters a density is drawn from */
const MIN_N = 8
const ROWS = ['Season', 'Site', 'Year'] as const
const OVERLAPS = ['None', 'Some', 'Ridge'] as const
const OVERLAP_FACTOR: Record<(typeof OVERLAPS)[number], number> = { None: 0.95, Some: 1.35, Ridge: 1.8 }

/**
 * Ridgeline — stacked densities, one row per group. The estate has no
 * matplotlib equivalent; it is the gallery chart that most directly answers
 * "does the distribution shift by season or by year?", which several notebooks
 * currently approach with separate histogram panels.
 *
 * Which sites feed it is the subset bar's job — the old per-chart site select
 * fought with the site chips (deselect Addis up there, pick Addis down here,
 * get an empty chart).
 */
export function Ridgeline({ rows, meta, field }: { rows: FilterRow[]; meta: MetaFile; field: string }) {
  const wrapRef = useRef<HTMLDivElement>(null)
  const { width } = useDimensions(wrapRef)

  // ordered rows (years) take their colours from a palette (lib/colourSchemes); seasons and sites keep theirs
  const colours = useColourScheme('ridgeline', 'sequential', 'Viridis')
  const o = useChartOptions('ridgeline', [
    { key: 'groupBy', label: 'Rows', choices: ROWS, default: 'Season' },
    { key: 'overlap', label: 'Overlap', choices: OVERLAPS, default: 'Some', title: 'How far each density may rise into the row above' },
    { key: 'clip', label: 'Clip to 1–99 %', toggle: true, default: true },
    { key: 'palette', when: (c) => c.groupBy !== 'Season' && c.groupBy !== 'Site', node: () => colours.picker },
  ])
  const groupBy = o.values.groupBy as (typeof ROWS)[number]
  const clip = o.values.clip as boolean
  const overlapMode = o.values.overlap as (typeof OVERLAPS)[number]
  const ramp = useMemo(() => d3.interpolateRgbBasis(colours.stops), [colours.stops.join()]) // eslint-disable-line react-hooks/exhaustive-deps

  const { groups, few } = useMemo(() => {
    const keyOf = (r: FilterRow) => (groupBy === 'Season' ? r.season : groupBy === 'Site' ? r.site : String(r.year ?? ''))
    const m = new Map<string, number[]>()
    for (const r of rows) {
      const v = r[field]
      if (typeof v !== 'number' || !Number.isFinite(v)) continue
      const k = keyOf(r)
      if (!k) continue
      if (!m.has(k)) m.set(k, [])
      m.get(k)!.push(v)
    }
    let order = [...m.keys()]
    if (groupBy === 'Season') order = meta.seasons.map((s) => s.name).filter((s) => m.has(s))
    else if (groupBy === 'Site') order = meta.sites.map((s) => s.name).filter((s) => m.has(s))
    else order = order.sort()

    const colorFor = (k: string) =>
      groupBy === 'Season'
        ? seasonColor(meta, k)
        : groupBy === 'Site'
          ? siteColor(meta, k)
          : ramp(order.indexOf(k) / Math.max(1, order.length - 1))

    return {
      groups: order.filter((k) => m.get(k)!.length >= MIN_N).map((k) => ({ name: k, values: m.get(k)!, color: colorFor(k) })),
      few: order.filter((k) => m.get(k)!.length < MIN_N).map((k) => `${k} (${m.get(k)!.length})`),
    }
  }, [rows, field, groupBy, meta, ramp])

  // Row labels can be long ("Belg (Feb-May, short rains)"), so the gutter is
  // sized from the actual text rather than a fixed margin that clips them.
  // …but on a narrow card (a phone) the gutter stops at ~55% of the width, so the ridges keep room and the
  // chart fits the card; names longer than that are cut with an ellipsis and keep their full text on hover
  const measured = useMemo(() => labelGutter(groups.map((g) => g.name), { size: 11.5, pad: 26, min: 77, max: 210 }), [groups])
  const labelPad = width ? Math.min(measured, Math.max(90, Math.round(width * 0.55))) : measured

  const [fit, onFit] = useFrameHeight()
  // how far a row's peak may rise into the row above: the ridgeline's defining
  // trick, but at 1.7 rows it reads as a collision, so it is a control
  const overlap = OVERLAP_FACTOR[overlapMode]
  // in a fitted tile the rows share the height: top margin + rows + bottom = rowH × (n + overlap − 1) + 82
  const rowH = fit === null ? 62 : Math.max(18, Math.min(62, (fit - 82) / Math.max(1, groups.length + overlap - 1)))
  const margin = { top: Math.ceil(rowH * (overlap - 1)) + 16, right: 26, bottom: 66, left: labelPad }
  const innerW = Math.max(110, width - margin.left - margin.right)
  const innerH = groups.length * rowH
  const height = innerH + margin.top + margin.bottom

  const allVals = groups.flatMap((g) => g.values)
  const [lo, hi] = clip ? robustDomain(allVals, 0.01, 0.99).domain : robustDomain(allVals, 0, 1).domain
  const x = d3.scaleLinear().domain([lo, hi]).range([0, innerW]).nice()
  const [dLo, dHi] = x.domain() as [number, number]
  const nOutside = allVals.filter((v) => v < dLo || v > dHi).length

  const grid = useMemo(() => d3.range(90).map((i) => dLo + ((dHi - dLo) * i) / 89), [dLo, dHi])
  const densities = useMemo(() => groups.map((g) => kde(g.values, grid)), [groups, grid])
  const maxDensity = d3.max(densities.flat()) ?? 1

  return (
    <ChartFrame
      id="ridgeline" onFit={onFit}
      title="Ridgeline — distribution shift across groups"
      subtitle="One density per group, stacked, all on one density scale: every ridge has the same area, so a tall one is a tight distribution, not a bigger group. Reading down the stack shows whether a season or a year moves the whole distribution or only its tail — a question the estate's separate histogram panels make you hold in your head. Use the site chips above to restrict it to one site."
      provenance="no matplotlib equivalent in the repo — a gallery chart the notebooks don't have · react-graph-gallery.com/ridgeline-plot"
      controls={o.controls()}
    >
      <div ref={wrapRef} className="chart-wrap">
        {groups.length === 0 ? (
          <Empty>No group has {MIN_N} or more filters with {field} in this subset.</Empty>
        ) : (
          <svg width={width} height={height} className="animated">
            <defs>
              <clipPath id="ridge-clip">
                <rect x={0} y={-margin.top} width={innerW} height={innerH + margin.top} />
              </clipPath>
            </defs>
            <g transform={`translate(${margin.left},${margin.top})`}>
              <g clipPath="url(#ridge-clip)">
                {groups
                  .map((g, i) => ({ g, i }))
                  .reverse()
                  .map(({ g, i }) => {
                    const dens = densities[i]
                    const yBase = i * rowH + rowH
                    const h = d3.scaleLinear().domain([0, maxDensity]).range([0, rowH * overlap])
                    const area = d3.area<number>().x((_, k) => x(grid[k])).y0(yBase).y1((_, k) => yBase - h(dens[k])).curve(d3.curveBasis)
                    return <path key={g.name} data-export-site={g.name} data-export-series={g.name} data-export-color={g.color} d={area(grid) ?? ''} fill={g.color} fillOpacity={0.62} stroke={g.color} strokeWidth={1.4} />
                  })}
              </g>

              {groups.map((g, i) => {
                const yBase = i * rowH + rowH
                return (
                  <g key={`lab-${g.name}`}>
                    <line x1={0} x2={innerW} y1={yBase} y2={yBase} stroke={INK.grid} strokeWidth={1} />
                    {/* short rows (a fitted dashboard tile) keep the name only; the count is in the tooltip */}
                    <text x={-10} y={rowH < 30 ? yBase - 2 : yBase - 5} textAnchor="end" fontSize={rowH < 30 ? 10.5 : 11.5} fill={INK.text} fontFamily={FONT.family}>
                      {clipText(g.name, labelPad - 22, { size: rowH < 30 ? 10.5 : 11.5 })}<title>{g.name}</title></text>
                    {rowH >= 30 && <text x={-10} y={yBase + 9} textAnchor="end" fontSize={10} fill={INK.muted} fontFamily={FONT.mono}>n = {g.values.length}</text>}
                  </g>
                )
              })}

              <XAxis scale={x} y={innerH + 14} label={withUnit(field, meta.field_units)} pick="field" />
            </g>
          </svg>
        )}
        {nOutside > 0 && (
          <Note>
            {nOutside} of {allVals.length} values fall outside the displayed range and are not drawn{clip ? ' — untick “clip” to include them' : ''}.
          </Note>
        )}
        {groups.length > 0 && few.length > 0 && <Note>Not drawn, fewer than {MIN_N} filters: {few.join(', ')}.</Note>}
        <ExcludedNote fields={[field]} />
      </div>
    </ChartFrame>
  )
}
