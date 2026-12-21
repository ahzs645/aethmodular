import { XAxis, YAxis } from '@/components/Axes'
import { useDimensions } from '@/hooks/useGalleryData'
import { useTooltip } from '@/hooks/useTooltip'
import { useGroupDomain } from '@/components/PanelGroup'
import { createSpectrumPlot } from '@ahzs645/graph-kit/react/SpectrumPlot'
export * from '@ahzs645/graph-kit/react/SpectrumPlot'

export const SpectrumPlot = createSpectrumPlot({ XAxis, YAxis, useDimensions, useTooltip, useGroupDomain })
