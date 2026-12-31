import { fitUncertainty } from '@/lib/fitUncertainty'
import { IdentityLine } from '@/components/RefLines'
import { RegressionLines, RegressionGroupLines, useRegressionSummary } from '@/components/RegressionOverlay'
import { PairFits, fitsFor, useRegressions } from '@/lib/regressionPrefs'
import { fitGroupingOption, useChartOptions } from '@/lib/chartOptions'
import { useChartGrouping } from '@/components/GroupingDialog'
import { bandRegressions, groupedRegressions, type FitGrouping } from '@/lib/siteRegression'
import { useEffect, useId, useLayoutEffect, useMemo, useRef, useState } from 'react'
import * as d3 from 'd3'
import { hexbin as d3Hexbin } from 'd3-hexbin'
import { ChartFrame, Empty, Note } from '@/components/ChartFrame'
import { ColorLegend } from '@/components/ColorLegend'
import { AxisSwap, XAxis, YAxis } from '@/components/Axes'
import { useDimensions } from '@/hooks/useGalleryData'
import { useTooltip } from '@/hooks/useTooltip'
import { axesForUnits, inDomain, pairDomain, type AxesOpts } from '@/lib/axes'
import { regression, fmt } from '@/lib/stats'
import { INK, MARGIN, FONT, withUnit } from '@/lib/theme'
import { useColourScheme } from '@/lib/colourSchemes'
import type { FilterRow, MetaFile } from '@/lib/types'
import { fidsProps, useFilterEdits } from '@/lib/filterEdits'
import { useFrameHeight } from '@/lib/chartFit'
import { useSearchParam } from '@/lib/url'
import { ScrubField } from '@/components/ScrubField'
import { useRegionBrush, type RegionTool } from '@/components/RegionBrush'
import { itemsInRegion, pixelsFromRegion, regionFromPixels, shapePath, type Region } from '@/lib/brushRegion'
import { useHighlightActions } from '@/lib/highlight'
import { pct } from '@/lib/format'
import { textWidth } from '@/lib/fitLabel'

const RADIUS_MIN = 6
const RADIUS_MAX = 30
import { ExcludedNote } from '@/lib/markedRows'
import { seasonColor, siteColor } from '@/lib/siteColours'

type Pt = [number, number, string]

/**
 * 2D density (hexbin) — 16 figures in the estate, all of them on the large
 * IMPROVE pool where a plain scatter overplots into a solid blob. Same idea
 * here: at 900+ filters the dense core of a crossplot is unreadable as points.
 * Reads the same x/y pair and the same axes policy as the scatterplot above,
 * so the two frames line up. (Log axes are ignored here: hex bins on a log
 * scale bin the pixels, not the data.)
 *
 * A box or a lasso dragged on the plot counts the filters inside it, on their values and not by whole hexes, and
 * prints the count and its share of the plotted filters in the shape (the regions of a Stanford diagram). It is the
 * page's brush too (lib/highlight `selected`), and a brush, made here or on another chart, outlines the hexes that
 * hold its filters: the ramp's palest step is close to the panel, so fading the others would not show them apart.
 */
export function DensityHexbin(props: DensityHexbinProps) {
  return <PairFits xUnit={props.meta.field_units?.[props.xField]} yUnit={props.meta.field_units?.[props.yField]}><DensityHexbinView {...props} /></PairFits>
}
interface DensityHexbinProps { rows: FilterRow[]; meta: MetaFile; xField: string; yField: string; axes: AxesOpts }
function DensityHexbinView({ rows, meta, xField, yField, axes }: DensityHexbinProps) {
  const wrapRef = useRef<HTMLDivElement>(null)
  const { width } = useDimensions(wrapRef)
  const tip = useTooltip(wrapRef)
  const edits = useFilterEdits()
  const { selected, setSelected } = useHighlightActions()
  // the dragged region in data units, and the pair it was drawn on: another pair has other axes, so it goes
  const [drawn, setDrawn] = useState<{ x: string; y: string; region: Region } | null>(null)
  const region = drawn && drawn.x === xField && drawn.y === yField ? drawn.region : null
  const clipId = useId()
  const { methods, grouping: chosenGrouping, setGrouping } = useRegressions()
  const MAX_SQUARE = 520

  const opts: AxesOpts = { ...axesForUnits(axes, meta.field_units?.[xField], meta.field_units?.[yField]), log: false }
  const pairedRows = useMemo(() => rows.filter(r => typeof r[xField] === 'number' && typeof r[yField] === 'number' && Number.isFinite(r[xField]) && Number.isFinite(r[yField])), [rows, xField, yField])
  // one site in view: a fit per site is the pooled fit, so it is not offered
  const oneSite = useMemo(() => new Set(pairedRows.map((r) => r.site)).size <= 1, [pairedRows])
  // one panel: every grouping applies, except a fit per site with a single site in view (it is the pooled fit)
  // the bins' colours (lib/colourSchemes): chosen by clicking the ramp under the plot
  const colours = useColourScheme('hexbin', 'sequential')
  // fits per band of the reader's grouping (components/GroupingDialog) instead of the gallery's fit grouping
  const { grp, picker, missingNote } = useChartGrouping('hexbin', pairedRows, () => o.set('byGroup', true))
  // the hexagons' radius in px, dragged or typed (the old 8 / 11 / 14 / 18 / 24 choices and links to them still read)
  const [radiusParam, setRadiusParam] = useSearchParam<string>('hexbin.radius', '14')
  const radius = Math.min(RADIUS_MAX, Math.max(RADIUS_MIN, Math.round(Number(radiusParam)) || 14))
  const o = useChartOptions('hexbin', [
    { key: 'radius', node: () => <span className="control" title="The hexagons' radius: drag sideways or click to type">
      Hex radius
      <ScrubField label="Hex radius" value={radius} onChange={(v) => setRadiusParam(String(v))} min={RADIUS_MIN} max={RADIUS_MAX} step={1} unit="px" width={84} />
    </span> },
    { key: 'groupPicker', node: () => picker },
    { key: 'byGroup', label: 'Fit per group', toggle: true, default: false, when: (c) => (c.estimators as number) > 0 && !!c.hasGroup,
      title: 'One fit per band of a grouping (high vs low iron, rain classes …), drawn over the same hexes' },
    fitGroupingOption({ bind: [chosenGrouping, setGrouping as (v: never) => void], when: (c) => (c.estimators as number) > 0 && !c.byGroup, offerSite: (c) => !c.oneSite,
      hiddenNote: (c) => ((c.estimators as number) > 0 && c.byGroup ? 'one fit per band' : null) }),
    { key: 'tool', label: 'Drag selects', default: 'box', title: 'Drag on the plot to count the filters in a region: they are highlighted on every chart of this tab',
      choices: [{ value: 'box', label: 'Box' }, { value: 'lasso', label: 'Lasso' }] },
    { key: 'region', when: () => !!region || !!selected, node: () => { const ids = region ? inside : [...selected!]; return <span className="control"><strong>{ids.length}</strong> selected
      <button type="button" className="btn quiet" disabled={!ids.length} onClick={() => edits.openGroup({ title: region ? `Region of ${yField} against ${xField}` : 'Selected filters', ids, fields: [xField, yField] })}>List</button>
      <button type="button" className="btn quiet" onClick={clearRegion}>Clear</button>
    </span> } },
  ], { estimators: methods.length, oneSite, hasGroup: !!grp })
  const grouping = o.values.grouping as FitGrouping
  const perBand = !!o.values.byGroup && !!grp
  // several fits drawn: per site or season (the gallery's grouping), or per band of the grouping
  const split = perBand || grouping !== 'pooled'
  const fitGroups = useMemo(() => perBand ? bandRegressions(pairedRows, grp!, {
    x: r => r[xField] as number, y: r => r[yField] as number, options: members => fitUncertainty(members, xField, yField, meta),
  }) : groupedRegressions(pairedRows, grouping, {
    x: r => r[xField] as number, y: r => r[yField] as number, site: r => r.site,
    season: r => r.season, seasonColor: r => seasonColor(meta, r.season),
    color: r => siteColor(meta, r.site),
    options: members => fitUncertainty(members, xField, yField, meta),
  }), [pairedRows, grouping, xField, yField, meta, perBand, grp])

  // [x, y, filter id]: the id rides along so a hex can list and exclude its filters
  const points = useMemo(
    () => pairedRows.map((r) => [r[xField] as number, r[yField] as number, r.id] as Pt),
    [pairedRows, xField, yField]
  )

  const [fit, onFit] = useFrameHeight()
  const availW = Math.max(120, width - MARGIN.left - MARGIN.right)
  const innerW = Math.min(availW, fit === null ? MAX_SQUARE : Math.max(100, fit - MARGIN.top - MARGIN.bottom))
  const innerH = innerW
  const svgWidth = innerW + MARGIN.left + MARGIN.right
  const siteFits = split && methods.length > 0

  const { x, y, stats, domain } = useMemo(() => {
    const xs = points.map((p) => p[0])
    const ys = points.map((p) => p[1])
    // Fit the same paired observations as the scatterplot.
    const stats = regression(xs, ys, fitUncertainty(rows.filter(r => typeof r[xField] === 'number' && typeof r[yField] === 'number' && Number.isFinite(r[xField]) && Number.isFinite(r[yField])), xField, yField, meta))
    const intercepts = fitGroups.flatMap(group => fitsFor(group.stats, methods).map(fit => fit.intercept))
    const domain = pairDomain(xs, ys, opts, intercepts)
    const scale = (d: [number, number], range: [number, number]) => {
      const s = d3.scaleLinear().domain(d).range(range)
      return opts.mode === 'Show intercept' ? s : s.nice()
    }
    return {
      x: scale(domain.x, [0, innerW]),
      y: scale(domain.y, [innerH, 0]),
      stats,
      domain,
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [points, rows, xField, yField, meta, methods, fitGroups, innerW, innerH, opts.identity, opts.mode, opts.float])

  const plotted = useMemo(() => points.filter((p) => inDomain(domain, p[0], p[1])), [points, domain])
  const inside = useMemo(() => (region ? itemsInRegion(plotted, region, (p) => p[0], (p) => p[1]).map((p) => p[2]) : []), [plotted, region])
  const clearRegion = () => { mine.current = null; setDrawn(null); setSelected(null) }

  const summary = useRegressionSummary({ stats, groups: siteFits ? fitGroups : undefined, width: svgWidth - 24 })
  const top = MARGIN.top + summary.height
  const svgHeight = innerH + top + MARGIN.bottom

  const bins = useMemo(() => {
    const hb = d3Hexbin<Pt>()
      .x((d) => x(d[0]))
      .y((d) => y(d[1]))
      .radius(radius)
      .extent([[0, 0], [innerW, innerH]])
    return hb(plotted).map((b) => Object.assign(b, { path: hb.hexagon() }))
  }, [plotted, x, y, radius, innerW, innerH])

  // the filters in the region, of those the axes show; the page's brush follows them when the view changes
  const shape = region && pixelsFromRegion(region, x, y)
  const mine = useRef<Set<string> | null>(null)
  useEffect(() => {
    if (!region) return
    const ids = inside.length ? new Set(inside) : null
    mine.current = ids
    setSelected(ids)
  }, [region, inside]) // eslint-disable-line react-hooks/exhaustive-deps
  // another chart's brush, or a cleared one, replaces this region
  useEffect(() => { if (selected !== mine.current) { mine.current = null; setDrawn(null) } }, [selected])
  const brush = useRegionBrush({ tool: o.values.tool as RegionTool, width: innerW, height: innerH, shape, filled: false, onEnd: (s) => {
    const next = s && regionFromPixels(s, (px) => x.invert(px), (py) => y.invert(py))
    if (next) setDrawn({ x: xField, y: yField, region: next }); else clearRegion()
  } })
  const maxCount = d3.max(bins, (b) => b.length) ?? 1
  const binTitle = (b: { x: number; y: number }) => `Hex at ${xField} ≈ ${fmt(x.invert(b.x), 2)}, ${yField} ≈ ${fmt(y.invert(b.y), 2)}`
  // the hex whose filters are in the side panel stays outlined until the panel closes
  const openTitle = edits.group?.title ?? null
  const color = d3.scaleQuantize<string>().domain([0, maxCount]).range(colours.stops)
  const [d0, d1] = x.domain() as [number, number]
  const originAxes = opts.mode === 'Show intercept' && d0 < 0 && (y.domain()[0] as number) < 0

  return (
    <ChartFrame
      id="hexbin" onFit={onFit}
      title="2D density (hexbin) — where the crossplot is actually dense"
      subtitle="The same pair and the same axes as the scatterplot, binned. Overplotting hides that most filters sit in a small low-loading core; the hexbin shows the mass of the data rather than its outline."
      provenance="stands in for 16 hexbin+plot+scatter figures · react-graph-gallery.com/2d-density-plot"
      controls={o.controls()}
    >
      <div ref={wrapRef} className={`chart-wrap centered${fit === null ? '' : ' fit-square'}`} style={fit === null ? undefined : { minHeight: fit }}>
        {points.length < 3 ? (
          <Empty>Fewer than 3 filters carry both fields in this subset.</Empty>
        ) : (
          <svg width={svgWidth} height={svgHeight} className="animated">
            <defs>
              <clipPath id={clipId}>
                <rect x={0} y={0} width={innerW} height={innerH} />
              </clipPath>
            </defs>
            <g transform="translate(12,6)">{summary.node}</g>
            <g className="regression-plot" transform={`translate(${MARGIN.left},${top})`}>
              {originAxes ? (
                <>
                  <YAxis scale={y} x={x(0)} label={withUnit(yField, meta.field_units)} gridWidth={innerW} gridFrom={0} labelX={-50} pick="y" />
                  <XAxis scale={x} y={y(0)} label={withUnit(xField, meta.field_units)} labelDy={innerH - y(0) + 40} pick="x" />
                </>
              ) : (
                <>
                  <YAxis scale={y} x={0} label={withUnit(yField, meta.field_units)} gridWidth={innerW} pick="y" />
                  <XAxis scale={x} y={innerH} label={withUnit(xField, meta.field_units)} pick="x" />
                </>
              )}

              <AxisSwap x={-42} y={innerH + 29} />
              {/* hexes centred near an edge would spill over the axes and their tick labels */}
              <g clipPath={`url(#${clipId})`} className="hexbin-plot" style={{ cursor: 'crosshair' }}
                onPointerDown={brush.onPointerDown} onClick={() => { if (selected) clearRegion() }}>
              {/* the empty plot takes the drag too; a click on it clears the selection */}
              <rect width={innerW} height={innerH} fill="transparent" />
              {bins.map((b, i) => {
                const title = binTitle(b)
                const ids = b.map((p) => p[2])
                const off = !!selected && !ids.some((id) => selected.has(id))
                return (
                  <path
                    key={i}
                    d={b.path}
                    transform={`translate(${b.x},${b.y})`}
                    fill={color(b.length)}
                    stroke={openTitle === title ? INK.fit : INK.panel}
                    strokeWidth={openTitle === title ? 2 : 0.4}
                    opacity={off ? 0.45 : undefined} data-off={off || undefined}
                    style={{ cursor: 'pointer' }}
                    {...fidsProps(ids, title)}
                    {...tip.bind(() => [`${b.length} filters`, `${xField} ≈ ${fmt(x.invert(b.x), 2)}`, `${yField} ≈ ${fmt(y.invert(b.y), 2)}`, 'click to list them · right-click to exclude'])}
                    onClick={(e) => { e.stopPropagation(); tip.hide(); edits.openGroup({ title, ids, fields: [xField, yField] }) }}
                  />
                )
              })}
              {selected && bins.filter((b) => b.some((p) => selected.has(p[2]))).map((b) => (
                <path key={`s${b.x},${b.y}`} className="hex-selected" d={b.path} transform={`translate(${b.x},${b.y})`} fill="none" stroke={INK.accent} strokeWidth={1} pointerEvents="none" />
              ))}
              {/* the open hex on top, so its outline is not covered by its neighbours */}
              {bins.filter((b) => binTitle(b) === openTitle).map((b) => (
                <path key="open" d={b.path} transform={`translate(${b.x},${b.y})`} fill="none" stroke={INK.fit} strokeWidth={2} pointerEvents="none" />
              ))}
              </g>

              <g clipPath={`url(#${clipId})`} pointerEvents="none">
                {opts.identity && <IdentityLine x1={x(d0)} y1={y(d0)} x2={x(d1)} y2={y(d1)} />}
                {stats && (
                  <>
                    {split ? <RegressionGroupLines groups={fitGroups} x={x} y={y} width={innerW} height={innerH} />
                      : <RegressionLines stats={stats} x={x} y={y} domain={x.domain()} width={innerW} height={innerH} />}
                  </>
                )}
              </g>
              {brush.layer}
              {shape && <RegionCount outline={shapePath(shape, innerH)} n={inside.length} of={plotted.length} width={innerW} />}
              {stats && opts.mode === 'Show intercept' && (
                <g pointerEvents="none" fontFamily={FONT.mono} fontSize={10.5}>
                  {fitGroups.flatMap(group => fitsFor(group.stats, methods).map(fit => <g key={group.name + fit.method}>
                    <circle cx={x(0)} cy={y(fit.intercept)} r={4.5} fill={INK.panel} stroke={group.color ?? fit.color} strokeWidth={2}
                      pointerEvents="visiblePainted" {...tip.bind([`${fit.label}${fitGroups.length > 1 ? ` · ${group.name}` : ''}`, `intercept b = ${fmt(fit.intercept, 3)}`])} />
                  </g>))}
                </g>
              )}

            </g>
          </svg>
        )}
        {/* no hexes, no key: an empty chart shows its message alone, as the other charts do */}
        {points.length >= 3 && <div className="legend">
          <ColorLegend scale={color} scheme={colours.scheme} label="filters per hex" format={(v) => String(Math.round(v))} />
        </div>}
        {domain.dropped > 0 && <Note>{domain.dropped} points below zero are outside the axes and not binned; they are still in the fit.</Note>}
        {perBand && missingNote('in the hexes but left out of the per-band fits')}
        <ExcludedNote fields={[xField, yField]} />
        {tip.node}
      </div>
    </ChartFrame>
  )
}

/** the region's outline and its count, in the middle of the shape and kept inside the plot; the saved figure has both */
function RegionCount({ outline, n, of, width }: { outline: string; n: number; of: number; width: number }) {
  const path = useRef<SVGPathElement>(null)
  const [box, setBox] = useState<{ x: number; y: number; width: number; height: number } | null>(null)
  useLayoutEffect(() => { setBox(path.current?.getBBox() ?? null) }, [outline])
  const text = `${n} of ${of} (${pct(of ? n / of : 0, n > 0 && n / of < 0.1 ? 1 : 0)})`
  const half = textWidth(text, 12, 700) / 2 + 4
  // over the shape when it is too small to hold the text, under its top edge when there is no room over it
  const tall = !!box && box.height >= 22 && box.width >= 2 * half
  return <g pointerEvents="none" className="region-count">
    <path ref={path} d={outline} fill="none" stroke={INK.fit} strokeWidth={1.5} />
    {box && <text x={Math.min(width - half, Math.max(half, box.x + box.width / 2))} y={tall ? box.y + box.height / 2 : box.y >= 18 ? box.y - 9 : box.y + box.height + 11}
      dy="0.35em" textAnchor="middle" fontSize={12} fontWeight={700} fontFamily={FONT.family} fill={INK.text}
      stroke={INK.panel} strokeWidth={4} strokeLinejoin="round" paintOrder="stroke">{text}</text>}
  </g>
}
