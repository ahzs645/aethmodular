import { SpectrumViewport, usePlotSelection, useSpectrumFrame, SpectrumShading } from '@/components/SpectrumViewport'
import { usePmfDisplay, SpectrumZoom, pmfGap } from './PmfSpectrumTools'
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
export function SpectrumPlot({ optionalRegions, auto, ...props }: ComponentProps<typeof Plot> & {
  /** Gaps in the fitted grid may be shaded on request. The trace always breaks at missing data. */
  auto?: number
  optionalRegions?: ComponentProps<typeof Plot>['regions']
}) {
  const { bands, narrow, scroll, shade } = usePlotSelection()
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
  const range = useMemo<[number, number] | undefined>(() => {
    if (props.window) return props.window
    let lo = Infinity, hi = -Infinity
    for (const { wn } of [...series ?? [], ...ribbons ?? []]) {
      if (!wn.length) continue
      lo = Math.min(lo, wn[0], wn[wn.length - 1])
      hi = Math.max(hi, wn[0], wn[wn.length - 1])
    }
    return Number.isFinite(lo) ? [hi, lo] : undefined
  }, [props.window, series, ribbons])
  return <SpectrumViewport scroll={scroll} range={range} auto={auto}>
    <Plot {...props} {...masked} regions={shade === 'on' && optionalRegions ? [...props.regions ?? [], ...optionalRegions] : props.regions}
      readoutFormat={bands.exclude.length && props.readoutFormat ? v => Number.isFinite(v) ? props.readoutFormat!(v) : '—' : props.readoutFormat}
      width={narrow ? undefined : props.width} minWidth={narrow ? 0 : props.minWidth}
      background={s => <>
        {background?.(s)}
        <SpectrumShading bands={bands} x={s.x} height={s.ih} />
      </>} />
  </SpectrumViewport>
}

/** One shared window for all linked PMF spectra, including separate facets and residuals. */
export function PmfSpectrumPlot({ height, ...props }: ComponentProps<typeof Plot>) {
  const frame = useSpectrumFrame()
  const view = usePmfDisplay(frame?.id ?? 'fixedprofiles', !!frame?.expanded)
  return <SpectrumPlot {...props} auto={height} height={view.height ?? height} window={view.range} optionalRegions={pmfGap}>
    {s => <>{props.children?.(s)}<SpectrumZoom {...s} change={view.setZoom} /></>}
  </SpectrumPlot>
}
