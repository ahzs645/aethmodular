import { createContext, useContext, useEffect, useState, type ReactNode, type RefObject } from 'react'

/**
 * The height a chart may draw at in a Dashboard tile, single view or fullscreen frame.
 * On a regular page each chart keeps its own height:
 *
 *   const fit = useFitHeight()
 *   const height = fit ?? 440
 *
 * The tile adjusts the number until the chart's frame fills the tile without overflow
 * (pages/DashboardPage), so a chart only has to draw taller for a larger number. A chart
 * with several panels divides the height between them; minimum legible sizes can still scroll.
 */
const FitCtx = createContext<number | null>(null)

export const ChartFit = ({ height, children }: { height: number | null; children: ReactNode }) =>
  <FitCtx.Provider value={height}>{children}</FitCtx.Provider>

export const useFitHeight = () => useContext(FitCtx)

/** A chart that computes geometry *above* its own ChartFrame cannot read the provider
 * inside the frame. Pass the returned onFit to that frame. Only the open chart resizes. */
type FrameHeight<H> = readonly [H, (height: number | null) => void]
export function useFrameHeight(): FrameHeight<number | null>
export function useFrameHeight(fallback: number): FrameHeight<number>
export function useFrameHeight(fallback: number | null = null): FrameHeight<number | null> {
  const host = useFitHeight()
  const [fullscreen, onFit] = useState<number | null>(null)
  return [fullscreen ?? host ?? fallback, onFit] as const
}

// Some plots take an explicit height already divided by their caller on the page or in a tile.
// Only replace that height in fullscreen. Nested Panels and FacetGrid still divide the fit.
const FullscreenCtx = createContext(false)
export const useFullscreenHeight = () => {
  const fit = useFitHeight()
  return useContext(FullscreenCtx) ? fit : null
}

/** Both a focused frame and a single enlarged panel have a fixed outer box. Fit the drawing
 * inside it, measuring what the title, controls, legend and any tables actually take. Keep the
 * frame mounted when entering/leaving focus so the plot and its interaction state survive. */
export function FullscreenFit({ frame, active, onFit, children }: {
  frame: RefObject<HTMLElement>; active: boolean; onFit?: (height: number | null) => void; children: ReactNode
}) {
  const [height, setHeight] = useState<number | null>(null)
  const parent = useContext(FullscreenCtx)
  // The frame ref belongs to an ancestor. On a direct link or new portal it attaches
  // after the child's layout effects, so wait until all the refs are in place.
  useEffect(() => {
    if (!active) return
    const box = frame.current
    const chart = box?.querySelector<HTMLElement>(':scope > .frame-body > .frame-chart')
    if (!box || !chart) return
    let fit: number | null = null
    let raf = 0, corrections = 0
    const measure = () => {
      raf = 0
      const rect = chart.getBoundingClientRect()
      const top = rect.top - box.getBoundingClientRect().top - box.clientTop + box.scrollTop
      // A wide spectrum can be shorter than its available space. Measure its CSS limit
      // so the sheet can grow again after a resize or a change of controls.
      const style = getComputedStyle(box)
      const limit = parseFloat(style.maxHeight) - parseFloat(style.borderTopWidth) - parseFloat(style.borderBottomWidth)
      const room = Math.floor((limit || box.clientHeight) - top - parseFloat(style.paddingBottom))
      // As in SingleFit, correct by the measured space left after drawing. If several plots
      // are stacked without a panel grid, share the correction so their heights don't oscillate.
      const rows = fit ? Math.max(1, Math.round(rect.height / fit)) : 1
      // Round down even for a fractional overflow. A scrollbar can otherwise appear just
      // as switching methods removes a row or wraps the last line of the explanation.
      const next = Math.max(175, Math.min(room, fit === null ? room : Math.floor(fit + (room - rect.height) / rows)))
      // Bound a layout that keeps switching between two line wraps. A later content
      // change (data loaded, notes opened) or window resize starts a fresh pass.
      if (fit !== null && (fit === next || ++corrections > 8)) {
        corrections = 0
        return
      }
      fit = next
      setHeight(next)
      onFit?.(next)
      // A capped plot (a wide spectrum) keeps its size until the fit falls below its cap, so nothing
      // resizes to call this again. While it overflows, measure once more after the redraw.
      if (rect.height > room && !raf) raf = requestAnimationFrame(() => { raf = requestAnimationFrame(measure) })
    }
    measure()
    const observer = new ResizeObserver(entries => {
      if (entries.some(entry => entry.target !== chart)) corrections = 0
      if (!raf) raf = requestAnimationFrame(measure)
    })
    observer.observe(box)
    observer.observe(chart)
    window.addEventListener('resize', measure)
    for (const el of box.querySelectorAll(':scope > :not(.frame-body), :scope > .frame-body > .frame-controls')) observer.observe(el)
    return () => {
      window.removeEventListener('resize', measure)
      observer.disconnect()
      cancelAnimationFrame(raf)
      onFit?.(null)
    }
  }, [active, frame, onFit])
  const fit = active ? height : null
  return <FullscreenCtx.Provider value={fit !== null || parent}>
    <FrameFit height={fit}>{children}</FrameFit>
  </FullscreenCtx.Provider>
}

/** In TV mode charts keep the sheet's settings but render a read-only view. */
const TvContext = createContext(false)
export const DashboardTV = TvContext.Provider
export const useDashboardTV = () => useContext(TvContext)

/** an inner plot height from a fitted outer one, never below `min` */
export const fitInner = (fit: number | null, margins: number, min = 80) =>
  fit === null ? null : Math.max(min, fit - margins)

/** Display context only: data keys and legend interactions retain their full site names. */
const SiteCtx = createContext<string | null>(null)
export const ChartSite = ({ name, children }: { name: string | null; children: ReactNode }) =>
  <SiteCtx.Provider value={name}>{children}</SiteCtx.Provider>
export const useChartLabel = () => {
  const site = useContext(SiteCtx)
  return (label: string) => site && label === site ? '' : site && label.startsWith(`${site} · `) ? label.slice(site.length + 3) : label
}

/**
 * Where a tile puts its chart's legends (the tile's ⋯ menu): auto (the first few, "+N more"),
 * bottom (every item), right (a column beside the chart: the chart measures that much narrower,
 * hooks/useGalleryData useDimensions), or off. Outside a tile: null, legends as everywhere.
 */
export type LegendMode = 'auto' | 'bottom' | 'right' | 'off'
export const LEGEND_MODES: readonly LegendMode[] = ['auto', 'bottom', 'right', 'off']
const LegendCtx = createContext<{ mode: LegendMode; reserve: number } | null>(null)
export const TileLegend = ({ mode, reserve, children }: { mode: LegendMode; reserve: number; children: ReactNode }) =>
  <LegendCtx.Provider value={{ mode, reserve }}>{children}</LegendCtx.Provider>
export const useTileLegend = () => useContext(LegendCtx)

/**
 * A ChartFrame's chart in single-chart view (lib/singleView): `height` to fill the window and every
 * legend item, as in a tile with its legend at the bottom. Null leaves the host's fit and legend
 * as they are; the providers are always there, so switching does not remount the chart.
 */
export function FrameFit({ height, children }: { height: number | null; children: ReactNode }) {
  const fit = useContext(FitCtx)
  const legend = useContext(LegendCtx)
  return <FitCtx.Provider value={height ?? fit}>
    <LegendCtx.Provider value={height === null ? legend : { mode: 'bottom', reserve: 0 }}>{children}</LegendCtx.Provider>
  </FitCtx.Provider>
}
