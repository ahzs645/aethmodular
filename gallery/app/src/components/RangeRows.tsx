import { useMemo, useRef } from 'react'
import * as d3 from 'd3'
import { XAxis } from '@/components/Axes'
import { Legend, useLegend, type LegendItem } from '@/components/Legend'
import { ScatterLayer } from '@/components/ScatterLayer'
import { useDimensions } from '@/hooks/useGalleryData'
import { useTooltip } from '@/hooks/useTooltip'
import { useFitHeight } from '@/lib/chartFit'
import { textWidth } from '@/lib/fitLabel'
import { f2 } from '@/lib/format'
import { baseFilterId, dotFill, useHighlightActions } from '@/lib/highlight'
import { hashUnit } from '@/lib/stats'
import { FONT, INK } from '@/lib/theme'

/**
 * Rows of ranges, one measure per row on its own axis (linear or log): a reference distribution as an
 * outer and an inner band with a median tick, single reference values as dashed ticks, and points (the
 * samples under test) as markers, with a verdict on the right saying where the points sit.
 *
 * Every layer is a legend series: clicking one hides it and each row's axis rescales to what is left;
 * pointing at one dims the others. The width follows the panel (the verdict drops under the axis when it
 * is narrow), the label gutter follows the labels, and the row height follows the fitted height in the
 * single-chart view and Dashboard tiles (lib/chartFit). Hover any mark for its values.
 *
 * Points and strip dots that carry a filter id (`ids`) are filters like any other chart's: they are drawn through
 * components/ScatterLayer, so they light up across the card on hover, a click pins the filter and opens its record,
 * and a right-click opens the filter menu. A `strip` series draws every filter of a reference population as a faint
 * dot over its band, so the band's members can be picked one by one.
 */
export interface RangeSeries {
  key: string
  label: string
  color: string
  /** band: the row's `band` (outer range, inner range, median); tick: one value per row; points: several (markers);
   *  strip: several, drawn small and faint (every filter of a reference population, over its band) */
  kind: 'band' | 'tick' | 'points' | 'strip'
  symbol?: 'diamond' | 'dot'
}
export interface RangeBand { lo?: number; q1?: number; mid?: number; q3?: number; hi?: number }
export interface RangeRow {
  key: string
  label: string
  /** the second line under the label, e.g. the unit */
  unit?: string
  log?: boolean
  /** the band series' values in this row (one band series per chart) */
  band?: RangeBand
  /** a tick series' value in this row, by series key */
  ticks?: Record<string, number | null | undefined>
  /** a points or strip series' values in this row, by series key */
  points?: Record<string, number[]>
  /** the filter each of those values belongs to, in the same order (null: not a filter); makes it pickable */
  ids?: Record<string, (string | null | undefined)[]>
  verdict?: { text: string; color: string; detail?: string }
  /** values in tooltips (default two decimals) */
  format?: (v: number) => string
  /** the axis's tick labels (default compact: 0.1, 1, 10, 2.5k) */
  tickFormat?: (v: number) => string
}

const ROW_H = 46
const VERDICT_GAP = 14
const compact = d3.format('~s')
const tickText = (v: number) => (Math.abs(v) >= 1000 ? compact(v) : d3.format('~g')(+v.toPrecision(3)))
const fin = (v: number | null | undefined): v is number => v != null && Number.isFinite(v)

/** one drawn point or strip dot: its row, series, value, filter and place in the row's plot */
interface RowMark { s: RangeSeries; v: number; j: number; id: string | null; key: string | null; at: [number, number] }

/** A population interval and median, also used in rows with multiple populations. */
export function RangeBandMarks({ band, x, cy, color, height = 16, outer = color, alpha = [0.25, 0.6],
  median = d3.color(color)?.darker(1.4).formatHex() ?? INK.text, ticks = [] }: {
  band: RangeBand; x: (v: number) => number; cy: number; color: string; height?: number; outer?: string
  alpha?: [number, number]; median?: string; ticks?: number[]
}) {
  const half = height / 2
  return <>
    {fin(band.lo) && fin(band.hi) && <rect x={x(band.lo)} y={cy - half} width={Math.max(1, x(band.hi) - x(band.lo))} height={height} fill={outer} fillOpacity={alpha[0]} />}
    {fin(band.q1) && fin(band.q3) && <rect x={x(band.q1)} y={cy - half} width={Math.max(1, x(band.q3) - x(band.q1))} height={height} fill={color} fillOpacity={alpha[1]} />}
    {fin(band.mid) && <line x1={x(band.mid)} x2={x(band.mid)} y1={cy - half - 2} y2={cy + half + 2} stroke={median} strokeWidth={2} />}
    {ticks.map((v, i) => <line key={i} x1={x(v)} x2={x(v)} y1={cy + half + 2} y2={cy + half + 7} stroke={median} strokeWidth={0.8} />)}
  </>
}

export function RangeRows({ rows, series, bandNames = ['5–95 %', '25–75 %'], pointTip, recordSource }: {
  rows: RangeRow[]
  series: RangeSeries[]
  /** what the outer and inner bands are, for the tooltip */
  bandNames?: [string, string]
  /** a point's tooltip lines; defaults to the series, the row and the value */
  pointTip?: (row: RangeRow, s: RangeSeries, value: number, index: number) => string[]
  /** the drawer's section title for a filter opened from here (default: "this chart") */
  recordSource?: string
}) {
  const ref = useRef<HTMLDivElement>(null)
  const { width } = useDimensions(ref)
  const tip = useTooltip(ref)
  const hl = useHighlightActions()
  const lg = useLegend()
  const fit = useFitHeight()
  const shown = series.filter((s) => lg.show(s.label))
  const op = (s: RangeSeries) => lg.dim(s.label)

  const labelW = useMemo(() => Math.min(240, Math.max(90, 16 + Math.max(0, ...rows.map((r) => Math.max(textWidth(r.label, 11.5, 600), textWidth(r.unit ?? '', 9.5))))) ), [rows])
  const verdictW = useMemo(() => Math.min(230, Math.max(0, ...rows.map((r) => r.verdict ? 14 + Math.max(textWidth(r.verdict.text, 10.5, 600), textWidth(r.verdict.detail ?? '', 9.5)) : 0))), [rows])
  // narrow: the verdict goes under its row's axis instead of beside it
  const stacked = verdictW > 0 && width - labelW - verdictW < 300
  const pw = Math.max(136, width - labelW - (stacked ? 0 : verdictW) - 16)
  const extra = stacked ? 2 * VERDICT_GAP : 0
  const rowH = fit === null ? ROW_H + extra : Math.max(ROW_H - 6 + extra, Math.min(96, (fit - 44) / Math.max(1, rows.length)))

  return (
    <div ref={ref} style={{ position: 'relative' }}>
      <svg width={labelW + pw + (stacked ? 0 : verdictW) + 16} height={rows.length * rowH + 8} fontFamily={FONT.family} style={{ display: 'block' }}>
        {rows.map((r, i) => {
          const fmt = r.format ?? f2
          const cy = i * rowH + Math.min(rowH / 2 - extra / 2, 26)
          const band = shown.find((s) => s.kind === 'band') ? r.band : undefined
          const vals = [
            ...(band ? [band.lo ?? band.q1, band.hi ?? band.q3] : []),
            ...shown.filter((s) => s.kind === 'tick').map((s) => r.ticks?.[s.key]),
            ...shown.filter((s) => s.kind === 'points' || s.kind === 'strip').flatMap((s) => r.points?.[s.key] ?? []),
          ].filter((v): v is number => fin(v) && (!r.log || v > 0))
          const ext = d3.extent(vals) as [number, number]
          const dom: [number, number] = !vals.length ? (r.log ? [1, 10] : [0, 1]) : ext[0] === ext[1] ? (r.log ? [ext[0] / 2, ext[0] * 2] : [ext[0] - 1, ext[0] + 1]) : ext
          const x = (r.log ? d3.scaleLog() : d3.scaleLinear()).domain(dom).range([0, pw]).nice()
          const bandSeries = series.find((s) => s.kind === 'band')
          // under its axis, a verdict starts at the axis, or further left when it would run off the right edge
          const verdictLen = r.verdict ? textWidth(r.verdict.text, 10.5, 600) + 8 + textWidth(r.verdict.detail ?? '', 9.5) : 0
          return <g key={r.key}>
            <text x={labelW - 10} y={cy} dy="0.32em" textAnchor="end" fontSize={11.5} fontWeight={600} fill={INK.text}>{r.label}</text>
            {r.unit && <text x={labelW - 10} y={cy + 13} dy="0.32em" textAnchor="end" fontSize={9.5} fill={INK.muted}>{r.unit}</text>}
            <g transform={`translate(${labelW},0)`}>
              {band && bandSeries && <g opacity={op(bandSeries)}>
                <RangeBandMarks band={band} x={x} cy={cy} color={bandSeries.color} />
              </g>}
              {shown.filter((s) => s.kind === 'tick').map((s) => {
                const v = r.ticks?.[s.key]
                if (!fin(v) || (r.log && v <= 0)) return null
                return <g key={s.key} opacity={op(s)}>
                  <line x1={x(v)} x2={x(v)} y1={cy - 13} y2={cy + 13} stroke={s.color} strokeWidth={2} strokeDasharray="2 2" />
                </g>
              })}
              <XAxis scale={x} y={cy + 12} tickCount={Math.max(2, Math.min(6, Math.floor(pw / 90)))} format={(tv) => (r.tickFormat ?? tickText)(+tv)} />
              <g transform={`translate(0,${i * rowH})`}>
                <RowMarks r={r} x={x} cy={cy - i * rowH} rowH={rowH} pw={pw} shown={shown} op={op} fmt={fmt} band={band} bandSeries={bandSeries}
                  bandNames={bandNames} tip={tip} pointTip={pointTip} onOpen={(m) => {
                    if (!m.id || !m.key) return
                    hl.openRecord({ id: m.id, source: recordSource ?? 'this chart', fields: [[r.label, `${fmt(m.v)} ${r.unit ?? ''}`.trim()]] })
                    hl.setPinned(m.key)
                  }} />
              </g>
            </g>
            {r.verdict && <g transform={stacked ? `translate(${Math.max(4, Math.min(labelW, labelW + pw + 12 - verdictLen))},${cy + 34})` : `translate(${labelW + pw + 14},${cy})`}>
              <text dy="0.32em" fontSize={10.5} fontWeight={600} fill={r.verdict.color}>{r.verdict.text}</text>
              {r.verdict.detail && <text x={stacked ? textWidth(r.verdict.text, 10.5, 600) + 8 : 0} y={stacked ? 0 : 13} dy="0.32em" fontSize={9.5} fill={INK.muted}>{r.verdict.detail}</text>}
            </g>}
          </g>
        })}
      </svg>
      <Legend {...lg.props} items={series.map((s): LegendItem => ({ label: s.label, color: s.color,
        shape: s.kind === 'band' ? 'band' : s.kind === 'tick' ? 'dashed' : s.kind === 'strip' || s.symbol === 'dot' ? 'dot' : 'diamond' }))} />
      {tip.node}
    </div>
  )
}

const STRIP_R = 2.2, POINT_AREA = 80

/**
 * One row's points and strip dots, through components/ScatterLayer (hover, pin, record, filter menu), and the row's
 * band and ticks' tooltips, which the pointer layer reports as a miss (nothing pickable near the pointer).
 */
function RowMarks({ r, x, cy, rowH, pw, shown, op, fmt, band, bandSeries, bandNames, tip, pointTip, onOpen }: {
  r: RangeRow; x: d3.ScaleContinuousNumeric<number, number>; cy: number; rowH: number; pw: number
  shown: RangeSeries[]; op: (s: RangeSeries) => number; fmt: (v: number) => string
  band?: RangeBand; bandSeries?: RangeSeries; bandNames: [string, string]
  tip: ReturnType<typeof useTooltip>
  pointTip?: (row: RangeRow, s: RangeSeries, value: number, index: number) => string[]
  onOpen: (m: RowMark) => void
}) {
  const marks = useMemo(() => shown.filter((s) => s.kind === 'points' || s.kind === 'strip').flatMap((s) => {
    const ids = r.ids?.[s.key]
    return (r.points?.[s.key] ?? []).flatMap((v, j): RowMark[] => {
      if (!fin(v) || (r.log && v <= 0)) return []
      const id = ids?.[j] ?? null
      // a strip spreads its dots over the band's height (a fixed jitter per filter), points sit on the line
      const y = s.kind === 'strip' ? cy - 6 + hashUnit(j) * 12 : cy
      return [{ s, v, j, id, key: id ? baseFilterId(id) : null, at: [x(v), y] }]
    })
  }), [r, x, cy, shown])
  const xy = useMemo(() => marks.map((m) => m.at), [marks])
  const shape = (m: RowMark, big: boolean) => m.s.kind === 'strip'
    ? <circle cx={m.at[0]} cy={m.at[1]} r={big ? 4.5 : STRIP_R} fill={m.s.color} />
    : <path d={d3.symbol(m.s.symbol === 'dot' ? d3.symbolCircle : d3.symbolDiamond, big ? POINT_AREA * 2 : POINT_AREA)() ?? ''} transform={`translate(${m.at[0]},${m.at[1]})`} fill={m.s.color} />
  const dots = useMemo(() => <>
    {marks.filter((m) => m.s.kind === 'strip').map((m, i) => <g key={`s${i}`} opacity={op(m.s)} {...dotFill('dense')}>{shape(m, false)}</g>)}
    {marks.filter((m) => m.s.kind === 'points').map((m, i) => <g key={`p${i}`} opacity={op(m.s)} stroke={INK.panel} strokeWidth={1}>{shape(m, false)}</g>)}
  </>, [marks, op]) // eslint-disable-line react-hooks/exhaustive-deps
  const tipOf = (m: RowMark) => {
    const lines = pointTip && m.s.kind === 'points' ? pointTip(r, m.s, m.v, m.j)
      : [m.id ? `${m.s.label}: ${m.id}` : m.s.label, `${r.label}: ${fmt(m.v)} ${r.unit ?? ''}`.trim()]
    return m.id ? [...lines, 'click to pin it on every chart and open its record'] : lines
  }
  // the band and the ticks under the pointer when no point is near it
  const miss = (e: React.MouseEvent<SVGRectElement> | null) => {
    if (!e) { tip.hide(); return }
    const [px, py] = d3.pointer(e)
    const tick = shown.filter((s) => s.kind === 'tick').find((s) => { const v = r.ticks?.[s.key]; return fin(v) && (!r.log || v > 0) && Math.abs(x(v) - px) <= 5 })
    if (tick) { tip.show(e, [tick.label, `${r.label}: ${fmt(r.ticks![tick.key]!)} ${r.unit ?? ''}`]); return }
    const lo = band?.lo ?? band?.q1, hi = band?.hi ?? band?.q3
    if (band && bandSeries && fin(lo) && fin(hi) && px >= x(lo) && px <= x(hi) && Math.abs(py - cy) <= 10) {
      tip.show(e, [r.label, bandSeries.label,
        ...(fin(band.lo) && fin(band.hi) ? [`${bandNames[0]}: ${fmt(band.lo)}–${fmt(band.hi)} ${r.unit ?? ''}`] : []),
        ...(fin(band.q1) && fin(band.q3) ? [`${bandNames[1]}: ${fmt(band.q1)}–${fmt(band.q3)}`] : []),
        ...(fin(band.mid) ? [`median ${fmt(band.mid)}`] : [])])
      return
    }
    tip.hide()
  }
  return <ScatterLayer items={marks} xy={xy} idOf={(m) => m.key} dots={dots} width={pw} height={rowH} tip={tip} tipOf={tipOf} hit={12}
    focus={(m) => <g stroke={INK.text} strokeWidth={2}>{shape(m, true)}</g>} focusR={(m) => (m.s.kind === 'strip' ? 4.5 : 9)}
    pickable={(m) => !!m.id} onPick={onOpen} onMiss={miss} />
}
