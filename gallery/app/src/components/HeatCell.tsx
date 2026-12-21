import { HeatCellBody, type HeatCellProps } from '@ahzs645/graph-kit/react/HeatCell'
export * from '@ahzs645/graph-kit/react/HeatCell'
import { useTheme } from '@/lib/colorTheme'

export function HeatCell(props: HeatCellProps) {
  useTheme() // inkOn picks the label for the cell as the current theme shows it
  return <HeatCellBody {...props} />
}
