import { useRef } from 'react'
import { useDimensions } from '@/hooks/useGalleryData'
import { useTooltip, type TipBody } from '@/hooks/useTooltip'
import { clipText, labelGutter } from '@/lib/fitLabel'
import { FONT, INK } from '@/lib/theme'

interface SummaryRow {
  key: string
  site: string
  color: string
  cells: string[]
  tip: TipBody
  selected?: boolean
  onPick?: () => void
}

/** Exportable site statistics. Size columns from the actual headings and values.
 * Draw each site's name last so it stays readable across long records on a phone. */
export function SiteSummary({ rows, columns, textColumn }: {
  rows: SummaryRow[]; columns: string[]; textColumn?: number
}) {
  const ref = useRef<HTMLDivElement>(null)
  const { width } = useDimensions(ref)
  const tip = useTooltip(ref)
  const labelW = labelGutter(rows.map(r => r.site), { size: 12, weight: 650, min: 92, max: Math.max(92, width * 0.42), pad: 32 })
  const widths = columns.map((name, j) => Math.max(
    labelGutter([name], { size: 11, pad: 14 }),
    labelGutter(rows.map(r => r.cells[j]), { size: 11, family: j === textColumn ? FONT.family : FONT.mono, pad: 14 })))
  let w = labelW
  const extra = Math.max(0, Math.min(24, (width - labelW - widths.reduce((a, b) => a + b, 0)) / columns.length))
  const xs = widths.map(size => { const x = w; w += size + extra; return x })
  const rowH = width < 600 ? 36 : 26, head = 28
  return <div className="chart-wrap" ref={ref}>
    <svg width={w} height={head + rows.length * rowH} fontFamily={FONT.family}>
      {columns.map((name, j) => <text key={name} x={xs[j] + 6} y={head - 9} fontSize={11} fill={INK.muted}>{name}</text>)}
      {rows.map((r, i) => {
        const fill = r.selected ? INK.tint : i % 2 ? INK.zebra : INK.panel
        return <g key={r.key} transform={`translate(0,${head + i * rowH})`} {...tip.bind(r.tip)}
          role={r.onPick ? 'button' : undefined} tabIndex={r.onPick ? 0 : undefined} aria-label={r.onPick ? `Select ${r.site}` : undefined}
          onClick={r.onPick} style={{ cursor: r.onPick ? 'pointer' : undefined }}
          onKeyDown={e => { if (r.onPick && (e.key === 'Enter' || e.key === ' ')) { e.preventDefault(); r.onPick() } }}>
          <rect width={w} height={rowH} fill={fill} />
          {r.cells.map((v, j) => <text key={j} x={xs[j] + 6} y={rowH / 2} dy="0.32em" fontSize={11}
            fontFamily={j === textColumn ? FONT.family : FONT.mono} fill={j === textColumn ? INK.text : INK.muted}>{v}</text>)}
          <g className={w > width ? 'pinned-labels' : undefined}>
            <rect width={labelW} height={rowH} fill={INK.panel} />
            <rect width={labelW} height={rowH} fill={fill} />
            <circle cx={10} cy={rowH / 2} r={5} fill={r.color} />
            <text x={22} y={rowH / 2} dy="0.32em" fontSize={12} fontWeight={r.selected ? 650 : 400} fill={INK.text}>
              {clipText(r.site, labelW - 30, { size: 12, weight: r.selected ? 650 : 400 })}
            </text>
          </g>
        </g>
      })}
      <g className={w > width ? 'pinned-labels' : undefined}>
        <rect width={labelW} height={head} fill={INK.panel} />
        <text x={6} y={head - 9} fontSize={11} fill={INK.muted}>Site</text>
      </g>
    </svg>
    {tip.node}
  </div>
}
