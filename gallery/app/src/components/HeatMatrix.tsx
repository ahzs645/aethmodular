import { ColorLegend } from '@/components/ColorLegend'
import { Key } from '@/components/Key'
import { useDimensions } from '@/hooks/useGalleryData'
import { useTooltip } from '@/hooks/useTooltip'
import { useFitHeight } from '@/lib/chartFit'
import { useTheme } from '@/lib/colorTheme'
import { createHeatMatrix } from '@ahzs645/graph-kit/react/HeatMatrix'
export * from '@ahzs645/graph-kit/react/HeatMatrix'

export const HeatMatrix = createHeatMatrix({ ColorLegend, Key, useDimensions, useTooltip, useFitHeight, useTheme })
