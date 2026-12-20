import * as d3 from 'd3'
import { HeatMatrix, type MatrixAxis, type MatrixCell } from '@/components/HeatMatrix'
import { useColourScheme } from '@/lib/colourSchemes'
import { fmt } from '@/lib/format'

/** Compact score tables share cell focus, touch selection, label pinning and a numeric legend. */
export function ComparisonMatrix({ name, rows, columns, rowLabel, columnLabel, cell, max, legend, format = v => fmt(v, 2), active, onPick }: {
  name: string; rows: MatrixAxis; columns: MatrixAxis; rowLabel: string; columnLabel: string
  cell: (row: number, col: number) => MatrixCell; max: number; legend: string
  format?: (v: number) => string; active?: [number, number]; onPick?: (i: number, j: number) => void
}) {
  const palette = useColourScheme(name, 'sequential')
  const color = d3.scaleQuantize<string>().domain([0, max || 1]).range(palette.stops)
  return <HeatMatrix ariaLabel={rowLabel + ' by ' + columnLabel + ' · ' + legend} rows={rows} columns={columns} rowHeader={rowLabel} colHeader={columnLabel}
    cellWidth={[68, 160]} cellHeight={48} fitRows={false} gap={3} center keyboard pinRowLabels wrapRows
    colLabels="wrap" labelSize={13} colLabelSize={12} rowLabelSize={12} rowLabelAlign="start"
    cell={(i, j) => {
      const value = cell(i, j)
      return active?.[0] === i && active[1] === j
        ? { ...value, outline: true, props: { ...value.props, strokeWidth: 2.5 } }
        : value
    }}
    onCell={onPick} focusCell={active} color={color} format={format}
    legend={{ scheme: palette.scheme, label: legend, width: 170, ticks: 4 }} />
}
