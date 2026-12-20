import { useRef } from 'react'
import { Marker } from '@/components/RefLines'
import * as d3 from 'd3'
import { XAxis } from '@/components/Axes'
import { useDimensions } from '@/hooks/useGalleryData'
import { useTooltip } from '@/hooks/useTooltip'
import { FONT, INK } from '@/lib/theme'
import { trim } from '@/lib/format'
import { clipText } from '@/lib/fitLabel'

/**
 * Grouped dot-interval rows (a forest plot): blocks of rows, e.g. one block per
 * season, each row a labelled estimate with its interval, one or more panels
 * side by side (slope and intercept), each with its agreement line. The one
 * implementation behind every "median and 10–90 %" strip on the research pages
 * (docs/gallery-chart-standards.md §2.3).
 */
export type IntervalShape = 'dot' | 'hollow' | 'square' | 'diamond'
export interface IntervalMark {
  mid: number | null | undefined
  lo?: number | null
  hi?: number | null
  color: string
  shape?: IntervalShape
  /** vertical offset within the row, to stack two marks (e.g. Addis above, IMPROVE below) */
  dy?: number
  /** marker radius; whisker drawn lighter for secondary marks */
  r?: number
  faint?: boolean
}
export interface IntervalRow {
  key: string; label: string; marks: IntervalMark[][]; tip?: string[]
  labelColor?: string
  /** right-hand annotation, e.g. "n=42" */
  note?: string
  selected?: boolean
  /** a bold label for the row a chart is about (not a selection) */
  strong?: boolean
  onClick?: () => void
}
export interface IntervalBlock { key: string; title?: string; color?: string; rows: IntervalRow[] }
export interface IntervalPanel {
  /** axis title under the panel */
  label: string
  /** the title opens the nearest axis picker for x (components/AxisChoices) */
  pick?: boolean
  /** agreement value, drawn as the reference line (1 for a slope, 0 for an intercept) */
  reference?: number
  /** heading above the panel when there are several */
  heading?: string
  domain?: [number, number]
  /** a labelled data value to compare against (dashed), e.g. the target group's own r */
  marker?: { value: number; label: string }
  /** draw each mark's interval from the panel's left edge (a lollipop stem) */
  stems?: boolean
  format?: (v: number) => string
}

export function IntervalStrip({ blocks, panels, labelWidth = 220, rowHeight = 20, blockGap = 14, minPanelWidth = 260, noteWidth = 0 }: {
  blocks: IntervalBlock[]
  panels: IntervalPanel[]
  labelWidth?: number
  rowHeight?: number
  blockGap?: number
  minPanelWidth?: number
  /** room for each row's right-hand note */
  noteWidth?: number
}) {
  const ref = useRef<HTMLDivElement>(null)
  const { width } = useDimensions(ref)
  const tip = useTooltip(ref)
  const panelGap = 28
  // the label column never takes more than ~42% of a narrow card (a phone), so the strip keeps room for
  // its marks; labels that no longer fit are cut with an ellipsis and keep their full text on hover
  const gutter = width ? Math.min(labelWidth, Math.max(110, Math.round(width * 0.42))) : labelWidth
  // Reserve a second line for row annotations when a phone cannot fit them beside the plot.
  const below = panels.length === 1 && width > 0 && noteWidth > 0 && width - gutter - noteWidth - 20 < 160
  const m = { top: panels.some((p) => p.heading || p.marker) ? 24 : 10, right: 20 + (below ? 0 : noteWidth), bottom: 44, left: gutter }
  // panels that cannot sit side by side at their minimum width stack, one strip each, instead of
  // pushing the page into a horizontal scroll
  const fits = !width || m.left + m.right + panels.length * minPanelWidth + panelGap * (panels.length - 1) <= width
  if (!fits && panels.length > 1) return (
    <div ref={ref} className="interval-stack">
      {panels.map((p, k) => (
        <IntervalStrip key={k} panels={[p]} labelWidth={labelWidth} rowHeight={rowHeight} blockGap={blockGap} minPanelWidth={minPanelWidth} noteWidth={noteWidth}
          blocks={blocks.map((b) => ({ ...b, rows: b.rows.map((r) => ({ ...r, marks: [r.marks[k] ?? []] })) }))} />
      ))}
    </div>
  )
  // a single strip on a card narrower than its minimum shrinks to the card instead of scrolling it
  const minPw = width ? Math.max(120, Math.min(minPanelWidth, width - m.left - m.right)) : minPanelWidth
  const pw = Math.max(minPw, (width - m.left - m.right - panelGap * (panels.length - 1)) / panels.length)
  const scales = panels.map((p, k) => {
    if (p.domain) return d3.scaleLinear().domain(p.domain).range([0, pw])
    const vals = blocks.flatMap((b) => b.rows.flatMap((r) => (r.marks[k] ?? []).flatMap((mk) => [mk.lo, mk.mid, mk.hi])))
      .filter((v): v is number => v != null && Number.isFinite(v))
    const extra = [...(p.reference != null ? [p.reference] : []), ...(p.marker ? [p.marker.value] : [])]
    return d3.scaleLinear().domain(d3.extent([...vals, ...extra]) as [number, number]).nice().range([0, pw])
  })
  // block layout: a title line (when the block has a title), its rows, then a gap; titles get their own
  // line so they never collide with long right-aligned row labels
  const stride = rowHeight + (below ? 14 : 0)
  const HEADER = 16
  let cursor = 0
  const layout = blocks.map((b) => {
    const top = cursor, rowsTop = top + (b.title ? HEADER : 0)
    cursor = rowsTop + b.rows.length * stride + blockGap
    return { b, top, rowsTop }
  })
  const ih = Math.max(rowHeight, cursor - blockGap)
  const w = m.left + panels.length * pw + (panels.length - 1) * panelGap + m.right
  const finite = (v: number | null | undefined): v is number => v != null && Number.isFinite(v)
  const mark = (mk: IntervalMark, x: d3.ScaleLinear<number, number>, cy: number, i: number, stems = false, selected = false) => {
    const y0 = cy + (mk.dy ?? 0), r = (mk.r ?? 4.5) + (selected ? 1 : 0), cx = finite(mk.mid) ? x(mk.mid) : null
    return <g key={i}>
      {stems && cx != null && <line x1={0} x2={cx} y1={y0} y2={y0} stroke={mk.color} strokeOpacity={0.45} strokeWidth={1.5} />}
      {selected && cx != null && <circle cx={cx} cy={y0} r={r + 1.5} fill="none" stroke={INK.text} strokeWidth={1} />}
      {finite(mk.lo) && finite(mk.hi) && <line x1={x(mk.lo)} x2={x(mk.hi)} y1={y0} y2={y0} stroke={mk.color} strokeWidth={mk.faint ? 1.4 : 1.8} strokeOpacity={mk.faint ? 0.45 : 0.8} />}
      {cx != null && (mk.shape ?? 'dot') === 'dot' && <circle cx={cx} cy={y0} r={r} fill={mk.color} />}
      {cx != null && mk.shape === 'hollow' && <circle cx={cx} cy={y0} r={r} fill={INK.panel} stroke={mk.color} strokeWidth={1.5} />}
      {cx != null && mk.shape === 'square' && <rect x={cx - r} y={y0 - r} width={2 * r} height={2 * r} fill={mk.color} />}
      {cx != null && mk.shape === 'diamond' && <path d={`M${cx} ${y0 - r} L${cx + r} ${y0} L${cx} ${y0 + r} L${cx - r} ${y0} Z`} fill={INK.panel} stroke={mk.color} strokeWidth={1} />}
    </g>
  }
  return (
    <div ref={ref} style={{ position: 'relative' }}>
      <svg width={w} height={ih + m.top + m.bottom} fontFamily={FONT.family}>
        <g transform={`translate(${m.left},${m.top})`}>
          {layout.map(({ b, top, rowsTop }, bi) => <g key={b.key}>
            {bi % 2 === 0 && blocks.length > 1 && <rect x={-m.left + 4} y={top - 3} width={w - 8} height={rowsTop - top + b.rows.length * stride + 4} fill={INK.page} />}
            {b.title && <text x={-m.left + 8} y={top + 11} fontSize={11.5} fontWeight={700} fill={b.color ?? INK.text}>
              {clipText(b.title, w - 16, { size: 11.5, weight: 700 })}{b.title.length > 0 && <title>{b.title}</title>}</text>}
          </g>)}
          {panels.map((p, k) => {
            const x = scales[k], left = k * (pw + panelGap)
            return <g key={k} transform={`translate(${left},0)`}>
              {p.heading && <text x={0} y={-10} fontSize={12} fontWeight={600} fill={INK.text}>{p.heading}</text>}
              {p.reference != null && <line x1={x(p.reference)} x2={x(p.reference)} y1={-4} y2={ih + 4} stroke={INK.axis} strokeOpacity={0.7} />}
              {p.marker && <g>
                <Marker orient="v" at={x(p.marker.value)} from={-6} to={ih + 4} />
                <text x={x(p.marker.value)} y={-10} textAnchor="middle" fontSize={10} fontFamily={FONT.mono} fill={INK.muted}>{p.marker.label}</text>
              </g>}
              <XAxis scale={x} y={ih + 4} tickCount={pw < 240 ? 3 : 6} label={clipText(p.label, pw + 16, { size: 12, weight: 600 })} labelDy={36} pick={p.pick ? 'x' : undefined} format={(v) => p.format ? p.format(+v) : trim(v, 2)} />
            </g>
          })}
          {layout.map(({ b, rowsTop }) => b.rows.map((r, j) => {
            const cy = rowsTop + j * stride + rowHeight / 2
            return <g key={`${b.key}|${r.key}`} {...(r.tip && tip.bind(r.tip))}
              onClick={r.onClick} style={r.onClick ? { cursor: 'pointer' } : undefined}>
              {/* the whole row answers the pointer, so its note follows along the line and not only over the marks */}
              {r.tip && <rect x={-m.left + 4} y={cy - rowHeight / 2} width={w - 8} height={stride} fill="transparent" />}
              {r.selected && <rect x={-m.left + 4} y={cy - rowHeight / 2} width={w - 8} height={stride} fill={INK.accent} fillOpacity={0.08} />}
              <text x={-10} y={cy} dy="0.32em" textAnchor="end" fontSize={11} fill={r.labelColor ?? INK.text} fontWeight={r.selected || r.strong ? 600 : 400}>
                {clipText(r.label, m.left - 14, { weight: r.selected || r.strong ? 600 : 400 })}{!r.tip && <title>{r.label}</title>}</text>
              {panels.map((p, k) => <g key={k} transform={`translate(${k * (pw + panelGap)},0)`}>{(r.marks[k] ?? []).map((mk, i) => mark(mk, scales[k], cy, i, p.stems, r.selected))}</g>)}
              {r.note && <text x={below ? 0 : w - m.left - m.right + 8} y={below ? cy + rowHeight / 2 + 5 : cy} dy="0.32em" fontSize={10.5} fontFamily={FONT.mono} fill={INK.muted}>{r.note}</text>}
              <rect x={-m.left + 4} y={cy - rowHeight / 2} width={w - 8} height={stride} fill="transparent" />
            </g>
          }))}
        </g>
      </svg>
      {tip.node}
    </div>
  )
}
