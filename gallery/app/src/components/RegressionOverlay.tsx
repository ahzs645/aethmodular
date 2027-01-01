import { useContext, useEffect, useId, useLayoutEffect, useRef, useState } from 'react'
import { fitColumns } from '@/lib/facets'
import { createPortal } from 'react-dom'
import { StatsInPlotCtx, TILE_CORNER_INNER, TileStatsCtx, useSingleView } from '@/lib/singleView'
import { useExportRender } from '@/lib/exportRender'
import { equation, fitsFor, useRegressions } from '@/lib/regressionPrefs'
import { fmt, type RegressionStats } from '@/lib/stats'
import { FONT, INK } from '@/lib/theme'
import { confidence, lineInterval } from '@/lib/regressionCI'
import type { Estimator } from '@/lib/regressionMethods'
import type { BeforeFit, RegressionGroup } from '@/lib/siteRegression'

export function RegressionBand({ stats, method, color, x, y, domain }: { stats: RegressionStats | null; method: Estimator; color: string; x: (v: number) => number; y: (v: number) => number; domain: number[] }) {
  const { showCI } = useRegressions()
  if (!showCI) return null
  const ci = confidence(stats, method)
  if (!ci) return null
  const points = Array.from({ length: 61 }, (_, i) => {
    const xv = domain[0] + (domain[1] - domain[0]) * i / 60
    const [lo, hi] = lineInterval(ci, xv)
    return { x: x(xv), lo: y(lo), hi: y(hi) }
  }).filter(p => [p.x, p.lo, p.hi].every(Number.isFinite))
  if (points.length < 2) return null
  const d = `M${points.map(p => `${p.x},${p.lo}`).join('L')}L${points.slice().reverse().map(p => `${p.x},${p.hi}`).join('L')}Z`
  return <path data-fit-uncertainty={method} d={d} fill={color} fillOpacity={0.14} pointerEvents="none"><title>{ci.description}; pointwise line confidence band</title></path>
}

/** the words for a fit's change, e.g. "slope 1.384 → 1.285 without 1 filter": before the reader's exclusions, then now */
export const slopeChange = (before: number, now: number, n: number) =>
  // the no-break spaces keep each half whole where a narrow box wraps it (wrapSummary)
  `slope\u00a0${fmt(before, 3)}\u00a0→\u00a0${fmt(now, 3)} without\u00a0${n}\u00a0filter${n === 1 ? '' : 's'}`.replace(/-/g, '−')

/** `before`: the fit with the reader's own exclusions put back, dotted under the fit itself */
export function RegressionLines({ stats, before, x, y, domain, width, height, color, label }: { stats: RegressionStats | null; before?: BeforeFit | null; x: (v: number) => number; y: (v: number) => number; domain: number[]; width: number; height: number; color?: string; label?: string }) {
  const { methods } = useRegressions()
  const id = useId()
  const fits = fitsFor(stats, methods)
  // Sample in data coordinates so a fit also follows log axes.
  const pathOf = (fit: { slope: number; intercept: number }) => {
    const points = Array.from({ length: 61 }, (_, i) => {
      const xv = domain[0] + (domain[1] - domain[0]) * i / 60
      return [x(xv), y(fit.slope * xv + fit.intercept)]
    }).filter(p => p.every(Number.isFinite))
    return points.length > 1 ? `M${points.map(p => p.join(',')).join('L')}` : null
  }
  return <g pointerEvents="none"><defs><clipPath id={id}><rect width={width} height={height} /></clipPath></defs><g clipPath={`url(#${id})`}>
    {fits.map(fit => <RegressionBand key={`band-${fit.method}`} stats={stats} method={fit.method} color={color ?? fit.color} x={x} y={y} domain={domain} />)}
    {fitsFor(before?.stats ?? null, methods).map(fit => {
      const d = pathOf(fit)
      return d && <path key={`before-${fit.method}`} data-fit-before={fit.method} d={d} fill="none" stroke={color ?? fit.color} strokeWidth={1.8} strokeOpacity={0.7} strokeDasharray="0.1 4.5" strokeLinecap="round"><title>{label ? `${label} · ` : ''}{equation(fit)} with your exclusions put back</title></path>
    })}
    {fits.map(fit => {
      const d = pathOf(fit)
      return d && <path key={fit.method} data-regression={fit.method} d={d} fill="none" stroke={color ?? fit.color} strokeWidth={2} strokeDasharray={fit.dash}><title>{label ? `${label} · ` : ''}{equation(fit)}{fit.assumption ? ` · ${fit.assumption}` : ''}</title></path>
    })}
  </g></g>
}

/** Shared content for the summary and specialised SVG legends. */
function readout(stats: RegressionStats | null, methods: Estimator[], showCI: boolean, title?: string, color?: string, before?: BeforeFit | null) {
  if (!stats) return null
  const fits = fitsFor(stats, methods)
  const old = new Map(fitsFor(before?.stats ?? null, methods).map(f => [f.method, f.slope]))
  const missingYork = methods.includes('york') && !fits.some(f => f.method === 'york')
  const firstCI = showCI ? fits.map(f => confidence(stats, f.method)).find(Boolean) : null
  const lines: { text: string; color: string; method?: Estimator }[] = [...(title ? [{ text: title, color: color ?? INK.text }] : []), { text: `n = ${stats.n} · R² = ${fmt(stats.r2, 3)}`, color: INK.text },
    ...(firstCI ? [{ text: firstCI.description.includes('month-block') ? '95 % CI · months within site' : '95 % CI · independent pairs assumed', color: INK.muted }] : []), ...fits.flatMap(f => {
    const ci = showCI ? confidence(stats, f.method) : null
    return [{ text: equation(f), color: color ?? f.color, method: f.method },
      // what the reader's exclusions did to this slope; never a second R², which would invite excluding until it looks better
      ...(before && old.has(f.method) ? [{ text: slopeChange(old.get(f.method)!, f.slope, before.n), color: INK.muted }] : []), ...(showCI ? ci ? [
      { text: `95 % slope [${fmt(ci.slope[0], 3)}, ${fmt(ci.slope[1], 3)}]`, color: color ?? f.color, method: f.method },
      { text: `95 % intercept [${fmt(ci.intercept[0], 3)}, ${fmt(ci.intercept[1], 3)}]`, color: color ?? f.color, method: f.method },
    ] : [{ text: '95 % CI unavailable (data / resamples)', color: INK.muted }] : [])]
  }),
    ...(missingYork ? [{ text: 'York unavailable: check uncertainties', color: INK.muted }] : [])]
  const note = [fits.find(f => f.method === 'york')?.assumption, ...(showCI ? fits.map(f => confidence(stats, f.method)?.description ?? 'CI unavailable: requires at least 8 pairs, 6 months per site for block resampling, and 90 % valid resamples') : [])].filter(Boolean).join('; ')
  return { lines, note }
}

const SUMMARY_FONT = 11
const SUMMARY_STEP = 16
const SUMMARY_GAP = 12

/** Wrap SVG text at a readable size, including long group names and CI notes. */
function wrapSummary(text: string, width: number) {
  const limit = Math.max(1, Math.floor((width - 16) / (SUMMARY_FONT * 0.62)))
  const lines: string[] = []
  let line = ''
  for (const word of text.split(/[^\S\u00a0]+/)) {
    if (line && line.length + word.length + 1 > limit) { lines.push(line); line = '' }
    // IDs and other unbroken labels must also fit the box.
    let rest = word
    while (rest.length > limit) { lines.push(rest.slice(0, limit)); rest = rest.slice(limit) }
    line = line ? `${line} ${rest}` : rest
  }
  if (line) lines.push(line)
  return lines
}

/**
 * A single placement rule for paired-data charts: reserve a summary above the
 * axes at every width. n / R² precede one equation per line. Multiple fits use
 * the same boxes, stacked on phones and up to two columns on wide panels.
 * The returned height is part of the SVG, so exports keep the exact layout.
 */
export function useRegressionSummary({ stats, before, compared = !!before, groups, width, maxWidth, enabled = true, panel }: {
  stats: RegressionStats | null
  /** the pooled fit before the reader's exclusions (a group carries its own) */
  before?: BeforeFit | null
  /** some panel of the chart has a `before`: every panel keeps room for its line, so their plots stay level */
  compared?: boolean
  groups?: RegressionGroup[]; width: number; enabled?: boolean
  /** above the axes, the summary may grow to this width (a square plot in a wider frame) so its boxes sit in one row;
   *  the returned `width` is what it took, for the caller to widen its SVG */
  maxWidth?: number
  /** a faceted chart's panel title: in the sidebar card it names whose fit this is, and pointing at it outlines that panel */
  panel?: { title: string; color?: string } | null
}) {
  const { methods, showCI } = useRegressions()
  // Where the summary goes, found from the DOM by a probe left in the chart:
  //   chart  above the axes (everywhere, and in an export as on screen)
  //   side   the chart in single-chart view (lib/singleView): the sidebar card, at its width; the plot keeps the height
  //          (unless the chart, or the viewer, keeps its statistics above the plot: StatsInPlotCtx)
  //   tile   a Dashboard tile: the box behind its ⓘ (components/ChartFrame TileCorner), at that box's width
  //   data   an export setting it inside the plot (lib/exportRender): hidden here, read by lib/export
  const single = useSingleView()
  const tileSlot = useContext(TileStatsCtx)
  const render = useExportRender()
  const inPlot = useContext(StatsInPlotCtx)
  const probe = useRef<SVGGElement>(null)
  const [place, setPlace] = useState<'chart' | 'side' | 'tile' | 'data'>('chart')
  // the sidebar card of a titled panel: pointing at the panel's plot lights up its card (the card outlines the plot)
  const card = useRef<HTMLDivElement>(null)
  const pointable = place === 'side' && !!panel
  useEffect(() => {
    const chart = probe.current?.closest('svg')?.parentElement
    if (!pointable || !chart) return
    const on = () => card.current?.classList.add('fit-pointed')
    const off = () => card.current?.classList.remove('fit-pointed')
    chart.addEventListener('mouseenter', on)
    chart.addEventListener('mouseleave', off)
    return () => { chart.removeEventListener('mouseenter', on); chart.removeEventListener('mouseleave', off); off() }
  }, [pointable])
  useLayoutEffect(() => {
    const el = probe.current
    const now = el && render?.panel.contains(el) ? (render.statsInside ? 'data' : 'chart')
      : el && tileSlot ? 'tile'
      : el && !inPlot && single.active && single.slot && el.closest('[data-single-active]') ? 'side' : 'chart'
    if (now !== place) setPlace(now)
  })
  const slot = place === 'side' ? single.slot : place === 'tile' ? tileSlot : null
  // the stats box's width (lib/singleView measures it, empty or not), never wider than its column; a tile's box is fixed
  if (place === 'tile' && slot) width = TILE_CORNER_INNER
  else if (slot) width = Math.max(140, single.slotWidth || slot.clientWidth || 240)
  const items = !enabled || !methods.length ? [] : groups ?? [{ stats, before, name: undefined, color: undefined }]
  const readouts = items.map(group => ({ group, r: readout(group.stats, methods, showCI, group.name, group.color, group.before) }))
  // as many columns as the longest readout line allows (lib/facets fitColumns): short group readouts sit side by side
  const longest = Math.max(0, ...readouts.flatMap(({ r }) => r ? r.lines.map(line => line.text.length) : []))
  const need = Math.ceil(longest * SUMMARY_FONT * 0.62) + 16, shown = readouts.filter(({ r }) => r).length
  // a square plot narrower than its frame: widen the summary toward the frame until its boxes fit one row (at most fitColumns' 4)
  if (place === 'chart' && maxWidth && maxWidth > width) {
    const row = Math.min(shown, 4) * (need + SUMMARY_GAP) - SUMMARY_GAP
    if (row > width) width = Math.min(maxWidth, row)
  }
  const columns = fitColumns(width, need, shown, { gap: SUMMARY_GAP })
  const cellWidth = (width - (columns - 1) * SUMMARY_GAP) / columns
  const boxes = readouts.flatMap(({ group, r }) => {
    if (!r) return []
    const lines = r.lines.flatMap(line => wrapSummary(line.text, cellWidth).map(text => ({ ...line, text })))
    // Reserve the same minimum height in adjacent pooled panels even when a
    // selected method or its CI is unavailable in one panel. CI adds one
    // shared resampling description, plus two interval lines per method.
    const minLines = (group.name ? 1 : 0) + 1 + methods.length * ((showCI ? 3 : 1) + (compared ? wrapSummary(slopeChange(1.234, 1.234, 2), cellWidth).length : 0)) + (showCI ? 1 : 0)
    return [{ ...r, raw: r.lines, lines, name: group.name, color: group.color, height: Math.max(minLines, lines.length) * SUMMARY_STEP + 12 }]
  })
  let height = 0
  let rowY = 0
  const positions = boxes.map((_, i) => {
    if (i % columns === 0) {
      rowY = height + (i ? SUMMARY_GAP : 0)
      const rowHeight = Math.max(...boxes.slice(i, i + columns).map(b => b.height))
      height = rowY + rowHeight
    }
    return { x: (i % columns) * (cellWidth + SUMMARY_GAP), y: rowY }
  })
  const node = boxes.length ? <g className="regression-summary" role="group" aria-label="Regression statistics" fontFamily={FONT.mono} fontSize={SUMMARY_FONT} pointerEvents="none">
    {boxes.map((box, i) => <g key={box.name ?? 'pooled'} transform={`translate(${positions[i].x},${positions[i].y})`} data-fit-site={box.name} data-export-color={box.color}>
      <rect width={cellWidth} height={box.height} rx={5} fill={INK.panel} stroke={INK.border} />
      {box.lines.map((line, j) => <text key={j} x={8} y={SUMMARY_STEP + 3 + j * SUMMARY_STEP} fill={line.color} data-regression-color={line.method}>{line.text}</text>)}
      {box.note && <title>{box.note}</title>}
    </g>)}
  </g> : null
  if (!node) return { height, node, width: 0 }
  if (place === 'data') return { height: 0, width: 0, node: <><g ref={probe} /><g data-export-stats="" display="none">
    {boxes.map((box) => <g key={box.name ?? 'pooled'} data-fit-site={box.name} data-export-color={box.color}>
      {box.raw.map((line, j) => <text key={j} fill={line.color} data-regression-color={line.method} data-line={line.text === box.name ? 'name' : undefined}>{line.text}</text>)}
    </g>)}
  </g></> }
  if (slot && place === 'tile') {
    // a tile's ⓘ box or column: one value per line (filters, R², then each line's slope and intercept), not the plot's box
    const outline = (on: boolean) => probe.current?.closest('svg')?.parentElement?.classList.toggle('fit-pointed', on)
    return { height: 0, width: 0, node: <><g ref={probe} />{createPortal(<>{items.map((group) => <FitStack key={group.name ?? 'pooled'} stats={group.stats} before={group.before}
      methods={methods} showCI={showCI} title={group.name ?? panel?.title} color={group.color ?? panel?.color} onPoint={panel ? outline : undefined} />)}</>, slot)}</> }
  }
  if (slot) {
    const outline = (on: boolean) => probe.current?.closest('svg')?.parentElement?.classList.toggle('fit-pointed', on)
    const side = <svg width={width} height={height} viewBox={`0 0 ${width} ${height}`}>{node}</svg>
    return { height: 0, width: 0, node: <><g ref={probe} />{createPortal(panel
      ? <div ref={card} className="regression-summary-side pointable" onMouseEnter={() => outline(true)} onMouseLeave={() => outline(false)}>
          <p className="side-fit-title">{panel.color && <span className="swatch" style={{ background: panel.color }} />}{panel.title}</p>
          {side}
        </div>
      : <div className="regression-summary-side">{side}</div>, slot)}</> }
  }
  return { height, width, node: <><g ref={probe} />{node}</> }
}

/** A fit's statistics stacked one per line, as label and value: a tile's ⓘ box or its column beside the plot. */
function FitStack({ stats, before, methods, showCI, title, color, onPoint }: {
  stats: RegressionStats | null; before?: BeforeFit | null; methods: Estimator[]; showCI: boolean; title?: string; color?: string; onPoint?: (on: boolean) => void
}) {
  if (!stats) return null
  const fits = fitsFor(stats, methods)
  const old = new Map(fitsFor(before?.stats ?? null, methods).map((f) => [f.method, f.slope]))
  const range = (r: [number, number]) => `${fmt(r[0], 3)} – ${fmt(r[1], 3)}`
  return <div className="fit-stack" onMouseEnter={onPoint && (() => onPoint(true))} onMouseLeave={onPoint && (() => onPoint(false))}>
    {title && <p className="fit-stack-title">{color && <span className="swatch" style={{ background: color }} />}{title}</p>}
    <dl>
      <dt>Filters</dt><dd>{stats.n.toLocaleString()}</dd>
      <dt>R²</dt><dd>{fmt(stats.r2, 3)}</dd>
    </dl>
    {fits.map((f) => {
      const ci = showCI ? confidence(stats, f.method) : null
      return <div key={f.method} className="fit-stack-line" style={{ ['--fit-color' as string]: color ?? f.color }}>
        <p className="fit-stack-method">{f.label}{f.assumption && <span title={f.assumption}> ⓘ</span>}</p>
        <dl>
          <dt>Slope</dt><dd>{fmt(f.slope, 3)}</dd>
          {before && old.has(f.method) && <><dt className="ci" title="The slope with your exclusions put back">with {before.n} back</dt><dd className="ci">{fmt(old.get(f.method), 3)}</dd></>}
          {ci && <><dt className="ci">95 %</dt><dd className="ci">{range(ci.slope)}</dd></>}
          <dt>Intercept</dt><dd>{fmt(f.intercept, 3)}</dd>
          {ci && <><dt className="ci">95 %</dt><dd className="ci">{range(ci.intercept)}</dd></>}
        </dl>
      </div>
    })}
    {methods.includes('york') && !fits.some((f) => f.method === 'york') && <p className="fit-stack-note">York unavailable: check uncertainties</p>}
  </div>
}

export function RegressionGroupLines({ groups, ...props }: Omit<Parameters<typeof RegressionLines>[0], 'stats' | 'color' | 'domain'> & { groups: RegressionGroup[] }) {
  return <>{groups.map(group => <g key={group.name} data-fit-site={group.name} data-export-color={group.color}>
    <RegressionLines {...props} stats={group.stats} before={group.before} color={group.color} label={group.name} domain={group.domain} />
  </g>)}</>
}
