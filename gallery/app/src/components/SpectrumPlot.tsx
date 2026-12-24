import { useId, useMemo, useRef, useState, type ComponentProps, type ReactNode } from 'react'
import * as d3 from 'd3'
import { XAxis, YAxis } from '@/components/Axes'
import { createCursor, CursorLine, type ChartCursor } from '@/components/ChartCursor'
import { useGroupDomain } from '@/components/PanelGroup'
import { usePmfDisplay, PmfZoomButtons, SpectrumZoom, pmfGap } from '@/components/PmfSpectrumTools'
import { Marker } from '@/components/RefLines'
import { RegionMarks, type Region } from '@/components/SpectralRegions'
import { SpectrumViewport, usePlotSelection, useSpectrumFrame, SpectrumShading } from '@/components/SpectrumViewport'
import { spectrumHeight, SpectrumSelection, SpectrumTools, useSpectrumZoom } from '@/components/SpectrumZoom'
import { useDimensions } from '@/hooks/useGalleryData'
import { useTooltip } from '@/hooks/useTooltip'
import { useFullscreenHeight } from '@/lib/chartFit'
import { nearestIndex } from '@/lib/spectra'
import { themed } from '@/lib/theme'
import { createSpectrumPlot, type SpectrumHighlight, type SpectrumSeries } from '@ahzs645/graph-kit/react/SpectrumPlot'
export * from '@ahzs645/graph-kit/react/SpectrumPlot'

const Plot = createSpectrumPlot({ XAxis, YAxis, useDimensions, useTooltip, useGroupDomain })
type PlotProps = ComponentProps<typeof Plot>
type Scales = Parameters<NonNullable<PlotProps['children']>>[0]
type Grid = ArrayLike<number>
const LEFT = 62  // the renderer's left margin

/** Apply the frame's excluded regions to copies only, including both edges of the IQR,
 * so a hidden channel has no hover value. */
function useMasked({ series, bands: ribbons, lookup }: Pick<PlotProps, 'series' | 'bands' | 'lookup'>) {
  const selected = usePlotSelection()
  const { bands } = selected
  const data = useMemo(() => {
    if (!bands.exclude.length) return { series, bands: ribbons, lookup }
    const mask = (wn: Grid, y: Grid) => Array.from(y, (v, i) => bands.hidden(wn[i]) ? NaN : v)
    return {
      series: series?.map(s => ({ ...s, y: mask(s.wn, s.y) })),
      bands: ribbons?.map(b => ({ ...b, lo: mask(b.wn, b.lo), hi: mask(b.wn, b.hi) })),
      lookup: lookup && ((id: string) => {
        const t = lookup(id)
        return t && { wn: t.wn, y: mask(t.wn, t.y) }
      }),
    }
  }, [bands, series, ribbons, lookup])
  return { ...selected, data }
}

const covers = (wn: Grid, at: number) => at >= Math.min(wn[0], wn[wn.length - 1]) && at <= Math.max(wn[0], wn[wn.length - 1])

/** The visible channels of one grid, with a point at each edge of the window so a coarse line reaches the
 * frame, and NaN inside a display gap. Traces on the same grid reuse the channel list. */
function windowOn(high: number, low: number, inGap: (wn: number) => boolean, log: boolean) {
  const grids = new Map<Grid, { wn: number[]; at: [number, number, number][] }>()
  const slice = (wn: Grid) => {
    let g = grids.get(wn)
    if (g) return g
    g = { wn: [], at: [] }
    const put = (v: number, a: number, b = a, t = 0) => { g!.wn.push(v); g!.at.push([a, b, t]) }
    const down = wn[0] > wn[wn.length - 1]
    for (let i = 0; i < wn.length; i++) {
      if (i) for (const edge of down ? [high, low] : [low, high]) {
        const a = wn[i - 1], b = wn[i]
        if (Math.min(a, b) < edge && edge < Math.max(a, b)) put(edge, i - 1, i, (edge - a) / (b - a))
      }
      if (wn[i] <= high && wn[i] >= low) put(wn[i], i)
    }
    grids.set(wn, g)
    return g
  }
  return {
    wn: (wn: Grid) => slice(wn).wn,
    values: (wn: Grid, y: Grid) => slice(wn).at.map(([a, b, t]) => {
      if (inGap(wn[a]) || (t && inGap(wn[b]))) return NaN
      if (!t) return y[a]
      return log ? y[a] ** (1 - t) * y[b] ** t : y[a] + t * (y[b] - y[a])
    }),
  }
}

/**
 * The shared spectrum renderer with the gallery's tools: a range, drag zoom, named regions and gaps
 * (components/SpectrumZoom), one cursor for linked plots, and the frame's excluded regions
 * (components/SpectrumViewport). The renderer keeps the scales, clipping, paths and axis ranges; this
 * wrapper hands it only the visible channels and draws the pointer layer over them.
 */
export function SpectrumPlot({ title, height: pageHeight = 300, window: win, regions, annotations, markers = [], yIgnore, minWidth,
  hover = 'nearest', cursor, highlight, dim, readoutFormat, background, children, actions, footer, width: fixedWidth, ...props }: Omit<PlotProps, 'regions'> & {
  regions?: readonly Region[]
  /** Share a wavenumber between readout plots. Arrow keys step along the first line's grid. */
  cursor?: ChartCursor
  /** Additional controls alongside the range and zoom buttons. */
  actions?: ReactNode
  /** Summary at the actual visible limits, including a drag inside a preset. */
  footer?: (high: number, low: number) => ReactNode
}) {
  const { bands, narrow, scroll, data } = useMasked(props)
  const { series = [], bands: ribbons = [], lookup } = data
  const ref = useRef<HTMLDivElement>(null)
  const clipId = `spec-back-${useId().replace(/[^\w-]/g, '')}`
  const { width: measured } = useDimensions(ref)
  const tip = useTooltip(ref)
  const [localHover, setLocalHover] = useState<string | null>(null)
  const [localPin, setLocalPin] = useState<string | null>(null)
  const [localCursor] = useState(createCursor)
  const cross = cursor ?? localCursor
  const hl: SpectrumHighlight = highlight ?? { hoverId: localHover, pinnedId: localPin, setHover: setLocalHover, setPinned: setLocalPin }
  const fullscreen = useFullscreenHeight()
  const width = narrow ? undefined : fixedWidth
  const height = fullscreen === null ? pageHeight : Math.min(fullscreen, spectrumHeight(width ?? measured))

  const extent = useMemo<[number, number]>(() => {
    if (win) return [Math.max(...win), Math.min(...win)]
    let lo = Infinity, hi = -Infinity
    for (const { wn } of [...series, ...ribbons]) {
      if (!wn.length) continue
      lo = Math.min(lo, wn[0], wn[wn.length - 1])
      hi = Math.max(hi, wn[0], wn[wn.length - 1])
    }
    return Number.isFinite(lo) ? [hi, lo] : [4000, 500]
  }, [win, series, ribbons])
  const chart = useMemo<Region[]>(() => [...(regions ?? []), ...(annotations ?? []).map(a =>
    ({ ...a, fill: a.fill ?? themed('#e8eef6', '#1f2b3a') }))], [regions, annotations])
  const zoom = useSpectrumZoom(...extent, { marks: chart })
  const { high, low, inGap, marks, gaps } = zoom
  const zoomed = zoom.k > 1
  const range = useMemo<[number, number]>(() => [high, low], [high, low])
  const shaded = useMemo(() => gaps ? [] : marks.filter(m => !m.custom), [gaps, marks])
  // A chart's clipped substrate bands stay out of the y range unless one of them is all that is shown.
  const ignore = yIgnore?.some(([a, b]) => low >= Math.min(a, b) && high <= Math.max(a, b)) ? undefined : yIgnore
  const { logY = false } = props

  const drawn = useMemo(() => {
    const cut = windowOn(high, low, inGap, logY)
    // The renderer samples every fourth channel of many traces for its y range. Zoomed in, that would miss a
    // narrow peak, so the traces are passed as faint lines, which it reads in full.
    const draw = (s: SpectrumSeries): SpectrumSeries => ({ ...s, wn: cut.wn(s.wn), y: cut.values(s.wn, s.y),
      ...(zoomed && s.role === 'trace' ? { role: 'line', opacity: s.opacity ?? 0.18, width: s.width ?? 0.8 } : {}) })
    return {
      series: [...series.filter(s => s.role === 'trace'), ...series.filter(s => s.role !== 'trace')].map(draw),
      bands: ribbons.map(b => ({ ...b, wn: cut.wn(b.wn), lo: cut.values(b.wn, b.lo), hi: cut.values(b.wn, b.hi) })),
      lookup: lookup && ((id: string) => {
        const t = lookup(id)
        return t && { wn: cut.wn(t.wn), y: cut.values(t.wn, t.y) }
      }),
    }
  }, [series, ribbons, lookup, high, low, inGap, logY, zoomed])

  const lines = series.filter(s => s.role !== 'trace')
  const linked = !!cursor && hover === 'readout'
  const onLeave = () => { cross.set(null); if (hover === 'nearest') hl.setHover(null); tip.hide() }
  const onMove = (e: React.PointerEvent<SVGRectElement>, { x, y }: Scales) => {
    const [mx, my] = d3.pointer(e)
    const wn = x.invert(mx)
    const mark = marks.slice().reverse().find(m => m.lo <= wn && wn <= m.hi)
    const bandLabel = mark && `${mark.short ?? mark.label ?? 'Band'} · ${mark.hi}–${mark.lo} cm⁻¹`
    if (gaps && bandLabel) {
      onLeave()
      tip.show(e, [bandLabel, 'Choose Shaded to see the traces.'])
      return
    }
    if (hover === 'readout') {
      const grid = lines[0]?.wn
      const at = linked && grid?.length ? grid[nearestIndex(grid, wn)] : wn
      cross.set(at)
      const rf = readoutFormat ?? ((v: number) => String(+v.toPrecision(4)))
      const rows = lines.map(s => {
        const i = covers(s.wn, at) ? nearestIndex(s.wn, at) : -1
        return `${s.label ?? s.id}: ${i >= 0 && !inGap(s.wn[i]) && Number.isFinite(s.y[i]) ? rf(s.y[i]) : '—'}`
      })
      tip.show(e, [`${linked ? at.toFixed(1) : Math.round(at)} cm⁻¹`, ...(bandLabel ? [bandLabel] : []), ...rows])
      return
    }
    // nearest trace within 8 px at the pointer's channel; one index per distinct grid
    const indices = new Map<Grid, number>()
    let best: SpectrumSeries | null = null, bestD = 8
    for (const s of series) {
      if (s.hoverable === false) continue
      let i = indices.get(s.wn)
      if (i == null) { i = covers(s.wn, wn) ? nearestIndex(s.wn, wn) : -1; indices.set(s.wn, i) }
      const v = i < 0 || inGap(s.wn[i]) ? null : s.y[i]
      if (v == null || !Number.isFinite(v)) continue
      const d = Math.abs(y(v) - my)
      if (d < bestD) { bestD = d; best = s }
    }
    if (best) { hl.setHover(best.id); tip.show(e, [...(best.tip ?? [best.label ?? best.id]), 'click to pin it']) }
    else { hl.setHover(null); tip.hide() }
  }
  const onKey = (e: React.KeyboardEvent<SVGRectElement>) => {
    if (e.key === 'Escape') { onLeave(); return }
    const grid = lines[0]?.wn
    if (!grid?.length || (e.key !== 'ArrowRight' && e.key !== 'ArrowLeft')) return
    e.preventDefault()
    e.stopPropagation()
    const from = cross.get()
    const step = (grid[0] > grid[grid.length - 1] ? 1 : -1) * (e.key === 'ArrowRight' ? 1 : -1)
    let i = nearestIndex(grid, from ?? (high + low) / 2) + (from === null ? 0 : step)
    while (i >= 0 && i < grid.length && inGap(grid[i])) i += step
    if (i >= 0 && i < grid.length && grid[i] <= high && grid[i] >= low) cross.set(grid[i])
    tip.hide()
  }
  const onClick = () => { if (hover === 'nearest') hl.setPinned(hl.hoverId && hl.hoverId !== hl.pinnedId ? hl.hoverId : null) }

  return <div style={{ width }}>
    {title && <div className="facet-title" style={{ marginLeft: LEFT }}>{title}</div>}
    <SpectrumTools zoom={zoom} actions={actions} />
    <SpectrumViewport scroll={scroll} range={range}>
      <div ref={ref} style={{ position: 'relative' }}>
        <Plot {...props} {...drawn} window={range} height={height} width={width} dim={dim} hover="none" highlight={hl}
          minWidth={narrow ? 0 : minWidth ?? (fullscreen === null ? undefined : 0)}
          regions={shaded} yIgnore={ignore} markers={markers.filter(mk => (mk.orient ?? 'v') === 'v')}
          background={s => <>
            <RegionMarks x={s.x} height={s.ih} regions={marks} gaps={gaps} />
            <SpectrumShading bands={bands} x={s.x} height={s.ih} />
            {background && <>
              <clipPath id={clipId}><rect width={Math.max(0, s.iw)} height={Math.max(0, s.ih)} /></clipPath>
              <g clipPath={`url(#${clipId})`}>{background(s)}</g>
            </>}
            {markers.map((mk, i) => mk.orient === 'h' && s.y(mk.at) >= 0 && s.y(mk.at) <= s.ih &&
              <Marker key={i} orient="h" at={s.y(mk.at)} from={0} to={s.iw} label={mk.label} color={mk.color} />)}
          </>}>
          {s => <>
            {children?.(s)}
            {hover === 'readout' && <CursorLine store={cross} project={s.x} y1={0} y2={s.ih} />}
            {/* the renderer's drawing group ignores the pointer; this layer takes it back */}
            <g pointerEvents="all">
              <SpectrumSelection zoom={zoom} width={Math.max(0, s.iw)} height={Math.max(0, s.ih)} clickable={hover === 'nearest' && !!hl.hoverId}
                onKeyDown={linked ? onKey : undefined} onMove={hover === 'none' ? undefined : e => onMove(e, s)}
                onLeave={onLeave} onClick={onClick} />
            </g>
          </>}
        </Plot>
        {tip.node}
      </div>
    </SpectrumViewport>
    {footer?.(high, low)}
  </div>
}

/** One shared window for all linked PMF spectra, including separate facets and residuals. The PMF
 * window, zoom and height belong to the frame (components/PmfSpectrumTools). Only the way back out of a zoom sits on the plot. */
export function PmfSpectrumPlot({ height, ...props }: PlotProps) {
  const frame = useSpectrumFrame()
  const view = usePmfDisplay(frame?.id ?? 'fixedprofiles', !!frame?.expanded)
  const { bands, narrow, scroll, shade, data } = useMasked(props)
  const { background, readoutFormat } = props
  return <SpectrumViewport scroll={scroll} range={view.range} auto={height}>
    <Plot {...props} {...data} height={view.height ?? height} window={view.range}
      regions={shade === 'on' ? [...props.regions ?? [], ...pmfGap] : props.regions}
      readoutFormat={bands.exclude.length && readoutFormat ? v => Number.isFinite(v) ? readoutFormat(v) : '—' : readoutFormat}
      width={narrow ? undefined : props.width} minWidth={narrow ? 0 : props.minWidth}
      background={s => <>
        {background?.(s)}
        <SpectrumShading bands={bands} x={s.x} height={s.ih} />
      </>}>
      {s => <>{props.children?.(s)}<SpectrumZoom {...s} view={view} /></>}
    </Plot>
    <PmfZoomButtons view={view} />
  </SpectrumViewport>
}
