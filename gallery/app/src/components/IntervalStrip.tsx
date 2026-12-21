import { XAxis } from '@/components/Axes'
import { useDimensions } from '@/hooks/useGalleryData'
import { useTooltip } from '@/hooks/useTooltip'
import { createIntervalStrip } from '@ahzs645/graph-kit/react/IntervalStrip'
export * from '@ahzs645/graph-kit/react/IntervalStrip'

export const IntervalStrip = createIntervalStrip({ XAxis, useDimensions, useTooltip })
