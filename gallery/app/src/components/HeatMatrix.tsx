import { ColorLegend } from '@/components/ColorLegend'
import { Key } from '@/components/Key'
import { useDimensions } from '@/hooks/useGalleryData'
import { useTooltip } from '@/hooks/useTooltip'
import { useFitHeight } from '@/lib/chartFit'
import { useTheme } from '@/lib/colorTheme'
import { useMemo, type ComponentProps } from 'react'
import { chemText } from '@/lib/format'
import { createHeatMatrix, type MatrixAxis } from '@ahzs645/graph-kit/react/HeatMatrix'
export * from '@ahzs645/graph-kit/react/HeatMatrix'

const Matrix = createHeatMatrix({ ColorLegend, Key, useDimensions, useTooltip, useFitHeight, useTheme })

/** row and column names as they are read (lib/format chemText); the keys, which clicks and links use, stay the data's own */
const read = (axis: MatrixAxis): MatrixAxis => axis.map((item) => typeof item === 'string'
  ? (chemText(item) === item ? item : { key: item, label: chemText(item) })
  : { ...item, label: chemText(item.label ?? item.key) })

export function HeatMatrix(props: ComponentProps<typeof Matrix>) {
  const rows = useMemo(() => read(props.rows), [props.rows])
  const columns = useMemo(() => read(props.columns), [props.columns])
  return <Matrix {...props} rows={rows} columns={columns} />
}
