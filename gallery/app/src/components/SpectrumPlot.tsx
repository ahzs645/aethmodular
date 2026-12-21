import { SpectrumViewport, usePlotSelection, SpectrumShading } from '@/components/SpectrumViewport'
import { useMemo, type ComponentProps } from 'react'
import { XAxis, YAxis } from '@/components/Axes'
import { useDimensions } from '@/hooks/useGalleryData'
import { useTooltip } from '@/hooks/useTooltip'
import { useGroupDomain } from '@/components/PanelGroup'
import { createSpectrumPlot } from '@ahzs645/graph-kit/react/SpectrumPlot'
export * from '@ahzs645/graph-kit/react/SpectrumPlot'

const Plot = createSpectrumPlot({ XAxis, YAxis, useDimensions, useTooltip, useGroupDomain })

/** Keep the renderer in charge of scales, clipping, cursor and pinning. Apply display gaps
 * to copies only, including both edges of the IQR, so a hidden channel has no hover value. */
export function SpectrumPlot(props: ComponentProps<typeof Plot>) {
  const { bands, narrow, scroll } = usePlotSelection()
  const { series, bands: ribbons, lookup, background } = props
  const masked = useMemo(() => {
    if (!bands.exclude.length) return { series, bands: ribbons, lookup }
    const mask = (wn: ArrayLike<number>, y: ArrayLike<number>) =>
      Array.from(y, (v, i) => bands.hidden(wn[i]) ? NaN : v)
    return {
      series: series?.map(s => ({ ...s, y: mask(s.wn, s.y) })),
      bands: ribbons?.map(b => ({ ...b, lo: mask(b.wn, b.lo), hi: mask(b.wn, b.hi) })),
      lookup: lookup && ((id: string) => {
        const t = lookup(id)
        return t && { wn: t.wn, y: mask(t.wn, t.y) }
      }),
    }
  }, [bands, series, ribbons, lookup])
  return <SpectrumViewport scroll={scroll}>
    <Plot {...props} {...masked}
      readoutFormat={bands.exclude.length && props.readoutFormat ? v => Number.isFinite(v) ? props.readoutFormat!(v) : '—' : props.readoutFormat}
      width={narrow ? undefined : props.width} minWidth={narrow ? 0 : props.minWidth}
      background={s => <>
        {background?.(s)}
        <SpectrumShading bands={bands} x={s.x} height={s.ih} />
      </>} />
  </SpectrumViewport>
}
