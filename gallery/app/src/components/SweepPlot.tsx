import type { ComponentProps } from 'react'
import { XAxis, YAxis } from '@/components/Axes'
import { useDimensions } from '@/hooks/useGalleryData'
import { useFullscreenHeight } from '@/lib/chartFit'
import { useTooltip } from '@/hooks/useTooltip'
import { useGroupDomain } from '@/components/PanelGroup'
import { createSweepPlot } from '@ahzs645/graph-kit/react/SweepPlot'
export * from '@ahzs645/graph-kit/react/SweepPlot'

const Plot = createSweepPlot({ XAxis, YAxis, useDimensions, useTooltip, useGroupDomain })

/** The renderer keeps its page height. In fullscreen it fills the frame, and a square plot grows to its shorter side. */
export function SweepPlot(props: ComponentProps<typeof Plot>) {
  const fullscreen = useFullscreenHeight()
  if (fullscreen === null) return <Plot {...props} />
  // 58 px: the renderer's top and bottom margins
  return <Plot {...props} height={fullscreen} square={props.square == null ? undefined : fullscreen - 58} />
}
