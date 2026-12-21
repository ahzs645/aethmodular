import { XAxis, YAxis } from '@/components/Axes'
import { useDimensions } from '@/hooks/useGalleryData'
import { useTooltip } from '@/hooks/useTooltip'
import { useGroupDomain } from '@/components/PanelGroup'
import { createSweepPlot } from '@ahzs645/graph-kit/react/SweepPlot'
export * from '@ahzs645/graph-kit/react/SweepPlot'

export const SweepPlot = createSweepPlot({ XAxis, YAxis, useDimensions, useTooltip, useGroupDomain })
