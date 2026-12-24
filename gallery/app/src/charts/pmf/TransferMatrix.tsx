import { useId, useMemo } from 'react'
import { scaleQuantize } from 'd3'
import { HeatMatrix, type MatrixAxis } from '@/components/HeatMatrix'
import { useColourScheme } from '@/lib/colourSchemes'
import { fmt } from '@/lib/format'
import { measureScale, type Measure } from '@/lib/pmfTransfer'
import { INK } from '@/lib/theme'

/** Every library (rows) scored on every site's later filters (columns), for one split or a set of test windows. */
export function TransferMatrix({ label, rows, columns, measure, windows, weak, pair, height, value, tip, onPick }: {
  label: string; rows: MatrixAxis; columns: MatrixAxis; measure: Measure; windows?: number
  /** columns whose local tests mostly fitted zero: every library scores alike there, so no colour is given */
  weak: boolean[]
  pair: [number, number]; height: number | null
  value: (r: number, c: number) => number | null | undefined
  tip: (r: number, c: number) => string[]
  onPick: (r: number, c: number) => void
}) {
  const hatch = 'pmf-weak-' + useId().replace(/\W/g, '')
  const gap = measure === 'Gap to local', count = measure === 'Test windows'
  const seq = useColourScheme('networkpmf', 'sequential', 'Blues'), div = useColourScheme('networkpmfgap', 'diverging')
  const palette = gap ? div : seq
  const { domain, unit } = measureScale(measure, windows)
  const color = useMemo(() => scaleQuantize<string>().domain(domain).range(palette.stops), [domain.join(), palette.stops.join()])
  const format = (v: number) => count ? String(Math.round(v)) : fmt(100 * v, gap && Math.abs(v) < .1 ? 1 : 0)
  const marked = !count && weak.some(Boolean)
  return <HeatMatrix ariaLabel={label} rows={rows} columns={columns} keyboard center pinRowLabels hover="cross" color={color} colLabels="rotate"
    rowHeader="Trained at" colHeader="Tested at" rowLabelAlign="start" maxLabelWidth={166} gap={1} radius={2} labelSize={10}
    cellWidth={[29, 52]} cellHeight={height ? Math.max(19, Math.min(28, (height - 240) / rows.length)) : 23}
    selectedRow={pair[0]} format={format} onCell={onPick}
    cell={(r, c) => {
      const v = value(r, c), here = r === pair[0] && c === pair[1], faded = marked && weak[c] && v != null
      return { value: v, label: v == null ? '–' : faded ? null : format(v), outline: r === c,
        fill: faded ? 'url(#' + hatch + ')' : undefined,
        stroke: here ? INK.accent : undefined, strokeWidth: here ? 2.5 : undefined,
        props: faded ? { 'data-weak': '' } : undefined,
        tip: [...tip(r, c), ...(faded ? ['Weak signal: at least half the local tests here fitted zero, so no colour'] : [])] }
    }}
    legendItems={marked ? [{ label: 'Hatched: at least half the local tests fitted zero', color: INK.muted, kind: 'faded' }] : undefined}
    legend={{ scheme: palette.scheme, width: 190, ticks: 5, label: measure + unit, format }}>
    {() => <defs><pattern id={hatch} width={6} height={6} patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
      <rect width={6} height={6} fill={INK.empty} /><line x1={0} y1={0} x2={0} y2={6} stroke={INK.axis} strokeWidth={1.4} />
    </pattern></defs>}
  </HeatMatrix>
}
