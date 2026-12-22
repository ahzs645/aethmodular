import { useMemo, type ComponentProps } from 'react'
import { XAxis } from '@/components/Axes'
import { useDimensions } from '@/hooks/useGalleryData'
import { useTooltip } from '@/hooks/useTooltip'
import { chemText } from '@/lib/format'
import { createIntervalStrip } from '@ahzs645/graph-kit/react/IntervalStrip'
export * from '@ahzs645/graph-kit/react/IntervalStrip'

const Strip = createIntervalStrip({ XAxis, useDimensions, useTooltip })

/** the shared strip with its row and group names as they are read (lib/format chemText); keys stay the data's own */
export function IntervalStrip(props: ComponentProps<typeof Strip>) {
  const blocks = useMemo(() => props.blocks.map((b) => ({
    ...b, title: b.title && chemText(b.title),
    rows: b.rows.map((r) => ({ ...r, label: chemText(r.label), note: r.note && chemText(r.note) })),
  })), [props.blocks])
  return <Strip {...props} blocks={blocks} />
}
