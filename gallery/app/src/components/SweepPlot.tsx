import { useRef, useState, type ReactNode } from 'react'
import { crossPath } from '@/lib/exclusionMode'
import * as d3 from 'd3'
import { XAxis, YAxis } from '@/components/Axes'
import { Marker, RefLine } from '@/components/RefLines'
import { useDimensions } from '@/hooks/useGalleryData'
import { useTooltip } from '@/hooks/useTooltip'
import { robustDomain } from '@/lib/axes'
import { useGroupDomain } from '@/components/PanelGroup'
import { extentOf, type Extent } from '@/lib/facets'
import { FONT, INK } from '@/lib/theme'
import { timeTickFormat } from '@/lib/timeTicks'

/**
 * The gallery's one "value against a setting" chart: a metric against PLS k,
 * a cutoff, a rank, a stage or a date, one line per series, with optional
 * intervals (a band, or whiskers on the points), the agreement value, labelled
 * markers and the chosen setting ringed (docs/gallery-chart-standards.md §2).
 *
 * x may be numbers (linear or log), dates (time) or category names (point,
 * in the order first seen). With `yClip`, points outside the clipped range are
 * drawn hollow at the edge and left out of the line, and the count is noted.
 * Hover names the nearest point (within 12 px); `onPoint` makes points clickable.
 */
/** log axes label only 1, 2 and 5 × 10ⁿ (and only 1 × 10ⁿ over many decades); the other ticks stay unlabelled */
function logLabel(x: d3.ScaleLogarithmic<number, number>) {
  const [a, b] = x.domain(), decades = Math.abs(Math.log10(b) - Math.log10(a))
  return (v: unknown) => {
    const n = +(v as number), m = n / 10 ** Math.floor(Math.log10(n) + 1e-9)
    const keep = decades > 3 ? Math.abs(m - 1) < 1e-6 : [1, 2, 5].some((t) => Math.abs(m - t) < 1e-6)
    return keep ? String(+n.toPrecision(2)) : ''
  }
}

export type SweepX = number | Date | string
export interface SweepPoint { x: SweepX; y: number | null | undefined; lo?: number | null; hi?: number | null; tip?: string[]; id?: string
  /** a bar series on a number scale: the bin the bar spans (x is its centre) */
  x0?: number; x1?: number
  /** Categories in one bar series can carry their own colour (e.g. season or direction of change). */
  barColor?: string; season?: string }
export interface SweepSeries {
  id: string
  label: string
  color: string
  points: SweepPoint[]
  dash?: string
  /** draw a dot at each point; default when a series has ≤ 60 points */
  marks?: boolean
  /** draw lo/hi as a shaded band (default) or as whiskers on the points */
  interval?: 'band' | 'whisker' | 'none'
  width?: number
  /** dot radius (default 3) */
  r?: number
  /** 'step' steps at each point; 'mid-step' steps halfway between points (bins given at their centres, see histogramSeries) */
  curve?: 'linear' | 'monotone' | 'step' | 'mid-step'
  /** a missing y breaks the line and band instead of joining its neighbours (a daily record with gaps) */
  gaps?: boolean
  /** opacity of the lo/hi band (default 0.15) */
  fill?: number
  /** Site or season identity for custom export colours. */
  site?: string; season?: string
  /** legend key, for `dim` */
  group?: string
  /**
   * draw each point as a bar from 0 (or the y range's edge) to y: on a point scale side by side with the other bar
   * series in each category, on a number scale across the point's bin (x0–x1). No line or dots; `fill` is its opacity
   */
  bar?: boolean
  /** false: dots only, no line joining them (a dot plot) */
  line?: boolean
  /** shift the series' points this many pixels along x (two series side by side in one category) */
  dodge?: number
  /** a label over each point or bar, e.g. its value */
  valueLabel?: (y: number) => string
}

/**
 * A histogram as a SweepPlot series: filled bars as one step outline, counts (or the share of `total`) per bin.
 * `edges` are the bin edges (counts.length + 1); `tip` names a bin. Each bin is a point at its centre, so hover
 * finds bins, plus a point at either outer edge so the outline closes on the axis range.
 */
export function histogramSeries({ id, label, color, edges, counts, total, fill = 0.45, tip, bars = false, ...rest }: {
  id: string; label: string; color: string; edges: number[]; counts: number[]
  /** divide each count by this (a share); else counts */
  total?: number
  /** band opacity: 0 for an outline only */
  fill?: number
  tip?: (i: number, value: number) => string[]
  /** one bar per bin, a gap between bars, instead of the step outline */
  bars?: boolean
} & Partial<Omit<SweepSeries, 'id' | 'label' | 'color' | 'points'>>): SweepSeries {
  const v = (c: number) => (total ? c / Math.max(1, total) : c)
  const n = counts.length
  if (bars) return { id, label, color, bar: true, fill, interval: 'none', ...rest,
    points: counts.map((c, i) => ({ x: (edges[i] + edges[i + 1]) / 2, x0: edges[i], x1: edges[i + 1], y: v(c), tip: tip?.(i, v(c)) })) }
  const at = (i: number) => ({ y: v(counts[i]), lo: fill ? 0 : null, hi: fill ? v(counts[i]) : null, tip: tip?.(i, v(counts[i])) })
  const points: SweepPoint[] = n ? [{ x: edges[0], ...at(0) }, ...counts.map((_, i) => ({ x: (edges[i] + edges[i + 1]) / 2, ...at(i) })), { x: edges[n], ...at(n - 1) }] : []
  return { id, label, color, points, curve: 'mid-step', marks: false, width: 1.4, fill, interval: fill ? 'band' : 'none', ...rest }
}
/**
 * One excluded filter under Filters → excluded: Mark (lib/markedRows): drawn as the muted × of
 * components/ScatterLayer where it falls inside the axes, never part of a series, the y range or a fit.
 */
export interface SweepMark { x: SweepX; y: number; tip?: string[] }
export interface SweepMarker { at: number | Date; label?: string; color?: string; labelSide?: 'left' | 'right' }
type XScale = d3.ScaleLinear<number, number> | d3.ScaleLogarithmic<number, number> | d3.ScaleTime<number, number> | d3.ScalePoint<string>

export function SweepPlot({
  series, xScale: kind, xDomain, xLabel, yLabel, yScale = 'linear', yDomain, yClip, include = [], reference,
  xMarkers = [], yMarkers = [], chosen = [], dividers = [], onPoint, height = 240, width: fixedWidth, title,
  dim, xFormat, yFormat, background, children, minWidth, pick, marks = [], barWidth = 0.6, square,
}: {
  series: SweepSeries[]
  xScale?: 'linear' | 'log' | 'time' | 'point'
  xDomain?: [number, number] | [Date, Date]
  xLabel?: string
  yLabel: string
  /** axis titles that open the nearest axis picker (components/AxisChoices): 'x', 'y' or both */
  pick?: 'x' | 'y' | 'both'
  yScale?: 'linear' | 'log'
  yDomain?: [number, number]
  /** quantiles for a clipped y range; outside points go hollow at the edge */
  yClip?: [number, number]
  /** values the y range must include (a reference, a floor) */
  include?: number[]
  /** the agreement value (1 for a slope, 0 for an intercept), drawn as a reference line */
  reference?: number
  xMarkers?: SweepMarker[]
  yMarkers?: { at: number; label?: string; color?: string }[]
  /** the chosen setting of a series, ringed */
  chosen?: { series: string; x: SweepX }[]
  /** point scale: a dotted divider after these categories, e.g. between IMPROVE and Addis stages */
  dividers?: string[]
  onPoint?: (s: SweepSeries, p: SweepPoint) => void
  height?: number
  width?: number
  title?: ReactNode
  dim?: (group: string) => number
  xFormat?: (v: any) => string
  yFormat?: (v: number) => string
  /** extra marks under the data, e.g. a guardrail box */
  background?: (s: { x: XScale; y: d3.ScaleContinuousNumeric<number, number>; iw: number; ih: number }) => ReactNode
  /** extra marks over the data (the escape hatch) */
  children?: (s: { x: XScale; y: d3.ScaleContinuousNumeric<number, number>; iw: number; ih: number }) => ReactNode
  /** default 260, or none when `width` is fixed (a facet) */
  minWidth?: number
  /** excluded filters drawn as × (Filters → excluded: Mark); their hover says why */
  marks?: readonly SweepMark[]
  /** point scale: the share of a category's step its bars fill together (default 0.6) */
  barWidth?: number
  /** a cross plot of two measurements: the plot area is square, at most this many px a side, and centred */
  square?: number
}) {
  const ref = useRef<HTMLDivElement>(null)
  const { width: measured } = useDimensions(ref)
  const tip = useTooltip(ref)
  const [hover, setHover] = useState<{ s: string; i: number } | null>(null)
  const m = { top: 12, right: 16, bottom: 46, left: 62 }
  const avail = Math.max(minWidth ?? (fixedWidth != null ? 0 : 260), fixedWidth ?? measured)
  const side = square != null ? Math.max(160, Math.min(square, avail - m.left - m.right)) : null
  const w = side != null ? side + m.left + m.right : avail
  const h = side != null ? side + m.top + m.bottom : height
  const iw = w - m.left - m.right, ih = h - m.top - m.bottom

  const all = series.flatMap((s) => s.points)
  const first = all.find((p) => p.x != null)?.x
  const k = kind ?? (first instanceof Date ? 'time' : typeof first === 'string' ? 'point' : 'linear')
  // in a panel group that shares ranges (components/PanelGroup), a numeric x and the y range follow the group's
  const numericX = (k === 'linear' || k === 'log') && !xDomain
  // a bar's edges count towards the x range, so a histogram's first and last bars stay inside the axes
  const xsAll = (k === 'linear' || k === 'log') ? all.flatMap((p) => [p.x as number, ...(p.x0 != null ? [p.x0] : []), ...(p.x1 != null ? [p.x1] : [])]).filter((v) => k !== 'log' || v > 0) : []
  const gx = useGroupDomain('x', numericX ? extentOf(xsAll) : null)
  let x: XScale
  if (k === 'point') x = d3.scalePoint<string>().domain([...new Set(all.map((p) => String(p.x)))]).range([0, iw]).padding(0.4)
  else if (k === 'time') x = d3.scaleTime().domain((xDomain as [Date, Date]) ?? (d3.extent(all, (p) => p.x as Date) as [Date, Date])).range([0, iw])
  else {
    const dom = (xDomain as [number, number]) ?? gx?.domain ?? (d3.extent(xsAll) as [number, number])
    x = (k === 'log' ? d3.scaleLog() : d3.scaleLinear()).domain(dom[0] == null ? [0, 1] : dom).range([0, iw])
    if (k === 'linear' && !xDomain && !gx?.final) (x as d3.ScaleLinear<number, number>).nice()
  }
  const px = (v: SweepX) => k === 'point' ? (x as d3.ScalePoint<string>)(String(v)) ?? 0 : (x as d3.ScaleLinear<number, number>)(v as number)
  // bar series: side by side in a category's slot (point scale), or across their bins (number scale)
  const bars = series.filter((s) => s.bar)
  const slot = k === 'point' ? (x as d3.ScalePoint<string>).step() * barWidth : 0
  const barBox = (s: SweepSeries, p: SweepPoint): [number, number] => {
    if (k === 'point') { const j = bars.indexOf(s), bw = slot / Math.max(1, bars.length); return [px(p.x) - slot / 2 + j * bw, bw] }
    const a = px(p.x0 ?? (p.x as number)), b = px(p.x1 ?? (p.x as number))
    return [Math.min(a, b) + 1, Math.max(0, Math.abs(b - a) - 2)]
  }
  /** where a series' point sits along x: its bar's centre, or the point shifted by the series' dodge */
  const sx = (s: SweepSeries, p: SweepPoint) => { if (s.bar) { const [b0, bw] = barBox(s, p); return b0 + bw / 2 } return px(p.x) + (s.dodge ?? 0) }

  const ys: number[] = []
  for (const p of all) for (const v of [p.y, p.lo, p.hi]) if (v != null && Number.isFinite(v) && (yScale !== 'log' || v > 0)) ys.push(v)
  const inc = [...include, ...(reference != null ? [reference] : []), ...yMarkers.map((mk) => mk.at)]
  const rd = yDomain ? { domain: yDomain, below: 0, above: 0 } : robustDomain(ys, yClip?.[0] ?? 0, yClip?.[1] ?? 1, { include: inc, fallback: yScale === 'log' ? [0.1, 1] : [0, 1] })
  const gy = useGroupDomain('y', yDomain ? null : rd.domain as Extent)
  const y = (yScale === 'log' ? d3.scaleLog() : d3.scaleLinear()).domain(gy?.domain ?? rd.domain).range([ih, 0]) as d3.ScaleContinuousNumeric<number, number>
  if (!yDomain && !gy?.final) y.nice()
  const [y0, y1] = y.domain()
  const clamped = (v: number) => v < Math.min(y0, y1) || v > Math.max(y0, y1)
  const py = (v: number) => y(Math.max(Math.min(y0, y1), Math.min(Math.max(y0, y1), v)))
  const curve = (c?: SweepSeries['curve']) => (c === 'monotone' ? d3.curveMonotoneX : c === 'step' ? d3.curveStepAfter : c === 'mid-step' ? d3.curveStep : d3.curveLinear)
  const ok = (v: number | null | undefined): v is number => v != null && Number.isFinite(v) && (yScale !== 'log' || v > 0)
  const nClamped = all.filter((p) => ok(p.y) && clamped(p.y)).length
  const fmtY = yFormat ?? ((v: number) => String(+v.toPrecision(3)))
  const op = (g?: string) => (g && dim ? dim(g) : 1)
  const isChosen = (s: SweepSeries, p: SweepPoint) => chosen.some((c) => c.series === s.id && String(c.x) === String(p.x))
  // Use the drawn radius for picking as well. A visible observation can lie
  // directly on top of a curve whose sampled vertices have no dots.
  const dotRadius = (s: SweepSeries, p: SweepPoint, selected: boolean) =>
    selected ? (s.r ?? 3) + 2 : (s.marks ?? s.points.length <= 60) || clamped(p.y as number) ? s.r ?? 3 : 0
  // the marks inside the axes, in plot pixels (they never widen the range, so one outside it is not drawn)
  const [xa, xb] = k === 'point' ? [-Infinity, Infinity] : (x as d3.ScaleLinear<number, number>).domain().map(Number)
  const shownMarks = marks.filter((mk) => ok(mk.y) && !clamped(mk.y) && (k === 'point' ? (x as d3.ScalePoint<string>)(String(mk.x)) != null : +(mk.x as number) >= Math.min(xa, xb) && +(mk.x as number) <= Math.max(xa, xb)))
    .map((mk) => ({ mk, at: [px(mk.x), y(mk.y)] as const }))
  const markPath = shownMarks.map(({ at }) => crossPath(at[0], at[1])).join('')

  const onMove = (e: React.MouseEvent<SVGRectElement>) => {
    const [mx, my] = d3.pointer(e)
    let best: { s: number; i: number } | null = null, bestD = 12, insideDot = false
    series.forEach((s, si) => s.points.forEach((p, i) => {
      if (!ok(p.y)) return
      // a bar answers anywhere over it, a point within 12 px
      const [b0, bw] = s.bar ? barBox(s, p) : [0, 0], base = s.bar ? py(0) : 0
      const d = s.bar && mx >= b0 && mx <= b0 + bw && my >= Math.min(base, py(p.y)) - 2 && my <= Math.max(base, py(p.y)) ? 0 : Math.hypot(sx(s, p) - mx, py(p.y) - my)
      const r = !s.bar && d <= (s.r ?? 3) + 2 ? dotRadius(s,p,isChosen(s,p)) : 0
      const hit = r > 0 && d <= r
      if (hit !== insideDot ? hit : d < bestD) {
        bestD = d
        insideDot = hit
        best = { s: si, i }
      }
    }))
    if (!best) {
      setHover(null)
      const near = shownMarks.reduce<{ d: number; tip?: string[] } | null>((b, { mk, at }) => {
        const d = Math.hypot(at[0] - mx, at[1] - my)
        return d < 10 && (!b || d < b.d) ? { d, tip: mk.tip } : b
      }, null)
      if (near) tip.show(e, near.tip ?? ['excluded filter: not in any fit, R² or count'])
      else tip.hide()
      return
    }
    const { s: si, i } = best as { s: number; i: number }
    const s = series[si], p = s.points[i]
    setHover({ s: s.id, i })
    const xs = p.x instanceof Date ? d3.timeFormat('%Y-%m-%d')(p.x) : xFormat ? xFormat(p.x) : String(p.x)
    tip.show(e, p.tip ?? [s.label, `${xLabel || 'x'}: ${xs}`, `${yLabel}: ${fmtY(p.y as number)}${p.lo != null && p.hi != null ? ` (${fmtY(p.lo)} to ${fmtY(p.hi)})` : ''}`, ...(onPoint ? ['click to select'] : [])])
  }
  const hs = hover ? series.find((s) => s.id === hover.s) : null
  const hp = hs ? hs.points[hover!.i] : null

  return (
    <div ref={ref} style={{ position: 'relative', width: fixedWidth }}>
      {title && <div className="facet-title" style={{ marginLeft: m.left }}>{title}</div>}
      <svg width={w} height={h} fontFamily={FONT.family} style={side != null ? { display: 'block', margin: '0 auto' } : undefined}>
        <g transform={`translate(${m.left},${m.top})`}>
          <YAxis scale={y as d3.ScaleLinear<number, number>} x={0} label={yLabel} tickCount={5} gridWidth={iw} labelX={-50} format={(v) => fmtY(+v)} pick={pick === 'y' || pick === 'both' ? 'y' : undefined} />
          <XAxis scale={x as d3.ScaleLinear<number, number>} y={ih} label={xLabel} tickCount={Math.max(3, Math.min(8, Math.floor(iw / 70)))} labelDy={38} pick={pick === 'x' || pick === 'both' ? 'x' : undefined}
            format={xFormat ?? (k === 'time' ? timeTickFormat(x.domain().map(Number) as [number, number]) : k === 'log' ? logLabel(x as d3.ScaleLogarithmic<number, number>) : undefined)} />
          {/* under everything else, so a shaded range never hides a reference line or a marker */}
          {background?.({ x, y, iw, ih })}
          {reference != null && !clamped(reference) && <RefLine orient="h" at={y(reference)} from={0} to={iw} />}
          {dividers.map((after) => {
            const dom = (x as d3.ScalePoint<string>).domain(), i = dom.indexOf(after)
            if (k !== 'point' || i < 0 || i >= dom.length - 1) return null
            const at = (px(dom[i]) + px(dom[i + 1])) / 2
            return <line key={after} x1={at} x2={at} y1={0} y2={ih} stroke={INK.axis} strokeDasharray="1 3" />
          })}
          {xMarkers.map((mk, i) => { const at = px(mk.at as number)
            return <Marker key={`x${i}`} orient="v" at={at} from={0} to={ih} label={mk.label} color={mk.color} labelSide={mk.labelSide ?? (at > iw * 0.7 ? 'left' : 'right')} labelDy={i * 12} /> })}
          {yMarkers.map((mk, i) => !clamped(mk.at) && <Marker key={`y${i}`} orient="h" at={y(mk.at)} from={0} to={iw} label={mk.label} color={mk.color} />)}
          <g pointerEvents="none">
            {markPath && <path className="scatter-marks" d={markPath} fill="none" stroke={INK.muted} strokeWidth={1.3} strokeOpacity={0.85} strokeLinecap="round" />}
            {series.map((s) => {
              // lines run in x order whatever order the points came in (categories keep theirs)
              // with gaps, a missing or clamped y breaks the line where it falls; else the line joins the drawable points
              const drawn = (p: SweepPoint) => ok(p.y) && !clamped(p.y as number)
              const pts = s.gaps ? [...s.points] : s.points.filter(drawn)
              if (k !== 'point') pts.sort((a, b) => +(a.x as number) - +(b.x as number))
              if (s.bar) return <g key={s.id} opacity={op(s.group)} data-export-site={s.site} data-export-season={s.season} data-export-color={s.site || s.season ? s.color : undefined}>
                {s.points.filter((p) => ok(p.y)).map((p, i) => { const [b0, bw] = barBox(s, p), y0 = py(0), y1 = py(p.y as number)
                  return <g key={i}>
                    <rect x={b0} width={bw} y={Math.min(y0, y1)} height={Math.abs(y0 - y1)} fill={p.barColor ?? s.color} fillOpacity={s.fill ?? 0.85}
                      data-export-season={p.season} data-export-color={p.season ? p.barColor ?? s.color : undefined} />
                    {s.valueLabel && <text x={b0 + bw / 2} y={Math.min(y0, y1) - 6} textAnchor="middle" fontSize={11} fill={INK.text}>{s.valueLabel(p.y as number)}</text>}
                  </g> })}
              </g>
              const band = (s.interval ?? 'band') === 'band' && pts.some((p) => ok(p.lo) && ok(p.hi))
              const at = (p: SweepPoint) => px(p.x) + (s.dodge ?? 0)
              return <g key={s.id} opacity={op(s.group)} data-export-site={s.site} data-export-season={s.season} data-export-color={s.site || s.season ? s.color : undefined}>
                {band && <path fill={s.color} fillOpacity={s.fill ?? 0.15} d={d3.area<SweepPoint>().defined((p) => ok(p.lo) && ok(p.hi)).curve(curve(s.curve))
                  .x(at).y0((p) => py(p.lo as number)).y1((p) => py(p.hi as number))(pts) ?? ''} />}
                {s.line !== false && <path fill="none" stroke={s.color} strokeWidth={s.width ?? 1.8} strokeDasharray={s.dash}
                  d={d3.line<SweepPoint>().defined(drawn).curve(curve(s.curve)).x(at).y((p) => y(p.y as number))(pts) ?? ''} />}
                {s.interval === 'whisker' && s.points.filter((p) => ok(p.lo) && ok(p.hi)).map((p, i) =>
                  <line key={`w${i}`} x1={at(p)} x2={at(p)} y1={py(p.lo as number)} y2={py(p.hi as number)} stroke={s.color} strokeWidth={1.2} strokeOpacity={0.7} />)}
                {s.points.filter((p) => ok(p.y)).map((p, i) => {
                  const out = clamped(p.y as number), ch = isChosen(s, p)
                  const r = dotRadius(s,p,ch)
                  if (!r) return null
                  return <circle key={i} cx={at(p)} cy={py(p.y as number)} r={r}
                    fill={out || ch ? INK.panel : s.color} stroke={s.color} strokeWidth={out || ch ? 1.6 : 0} />
                })}
                {s.valueLabel && s.points.filter((p) => ok(p.y)).map((p, i) =>
                  <text key={`v${i}`} x={at(p)} y={py(p.y as number) - (s.r ?? 3) - 5} textAnchor="middle" fontSize={11} fill={INK.text}>{s.valueLabel!(p.y as number)}</text>)}
              </g>
            })}
            {children?.({ x, y, iw, ih })}
            {hp && hs && ok(hp.y) && !hs.bar && <circle cx={sx(hs, hp)} cy={py(hp.y)} r={6} fill="none" stroke={INK.text} strokeWidth={1.4} />}
            {hp && hs && ok(hp.y) && hs.bar && (() => { const [b0, bw] = barBox(hs, hp), y0 = py(0), y1 = py(hp.y as number)
              return <rect x={b0} width={bw} y={Math.min(y0, y1)} height={Math.abs(y0 - y1)} fill="none" stroke={INK.text} strokeWidth={1.4} /> })()}
            {nClamped > 0 && <text x={iw} y={-2} textAnchor="end" fontSize={10} fill={INK.muted}>{nClamped} point{nClamped > 1 ? 's' : ''} beyond the range, drawn hollow at the edge</text>}
          </g>
          <rect width={iw} height={ih} fill="transparent" style={{ cursor: onPoint && hover ? 'pointer' : 'default' }}
            onMouseMove={onMove} onMouseLeave={() => { setHover(null); tip.hide() }}
            onClick={() => { if (onPoint && hover) { const s = series.find((q) => q.id === hover.s); if (s) onPoint(s, s.points[hover.i]) } }} />
        </g>
      </svg>
      {tip.node}
    </div>
  )
}
