import { useLayoutEffect, useMemo, useRef, useState, useSyncExternalStore, type ReactNode } from 'react'
import { pointer, type ScaleLinear } from 'd3'
import { useSearchParam } from '@/lib/url'
import { windows } from '@/lib/fixedPmf'
import { INK } from '@/lib/theme'
import { Select } from './Controls'
import { ScrubField } from './ScrubField'
import { useRegionBrush } from './RegionBrush'
import { Legend, useLegend, toggleIn } from './Legend'

type Range = [number, number]
export const pmfGap = [{ lo: 2300, hi: 2500, label: 'PMF gap', get fill() { return INK.shade } }]
// Display-only slices stay out of the four analytical bands.
const choices: Record<string, Range> = { ...windows, '4000–2500': [4000, 2500], '2300–1520': [2300, 1520] }
const bounds = (range: Range) => range.map(v => Math.round(v)).join('–') + ' cm⁻¹'
/** A zoom stays inside the chosen window, and never lands wholly in the gap the fit left out. */
const allowed = (hi: number, lo: number, base: Range) => hi <= base[0] && lo >= base[1] && hi - lo >= 5 && (hi > 2500 || lo < 2300)
const modifier = /Mac|iP(hone|ad)/.test(globalThis.navigator?.platform ?? '') ? '⌘' : 'Ctrl'
const gestures = 'Drag to zoom. Shift-drag to pan. Pinch or ' + modifier + ' + scroll to zoom at the pointer. Double-click to reset.'
const windowName = (key: string) => (/^\d/.test(key) ? '' : key + ' · ') + bounds(choices[key])

/** The profile dialog of the network view keeps its own window: it shows other libraries than Fixed profiles does.
 * The charts on the Fixed profiles page share theirs. */
const displayKey = (id: string) => id === 'networkpmf' ? 'networkpmf' : 'fixed'

/** A scroll or pan moves every linked plot at once and reaches the URL when it settles: browsers limit how often a
 * page may rewrite its address. */
const moving = new Map<string, string>()
const watchers = new Set<() => void>()
const move = (key: string, zoom: string | null) => {
  if (zoom === null ? !moving.delete(key) : moving.get(key) === zoom) return
  if (zoom !== null) moving.set(key, zoom)
  watchers.forEach(f => f())
}
const watch = (f: () => void) => { watchers.add(f); return () => { watchers.delete(f) } }

export function usePmfDisplay(id: string, expanded: boolean) {
  const key = displayKey(id)
  const [window, change] = useSearchParam<string>(key + '.window', 'Full spectrum', Object.keys(choices))
  const [saved, save] = useSearchParam<string>(key + '.zoom', '')
  const zoom = useSyncExternalStore(watch, () => moving.get(key)) ?? saved
  const [height, setHeight] = useSearchParam<string>(id + (expanded ? '.expandedHeight' : '.plotHeight'), '')
  const base = choices[window]
  const [hi, lo] = zoom.split(',').map(Number)
  const zoomed = zoom !== '' && allowed(hi, lo, base)
  const range = useMemo<Range>(() => zoomed ? [hi, lo] : base, [zoomed, hi, lo, base])
  const size = Number(height)
  const setZoom = (v: string) => { save(v); move(key, null) }
  return { range, base, window, setWindow: (v: string) => { change(v); setZoom('') }, zoomed, setZoom,
    preview: (v: string) => move(key, v), moving: () => moving.has(key), height: size >= 150 && size <= 1000 ? size : null, setHeight }
}

export function PmfSpectrumTools({ id, expanded, auto, children }: {
  id: string; expanded: boolean; auto: number; children: ReactNode
}) {
  const view = usePmfDisplay(id, expanded)
  return <div className="pmf-plot-tools">
    <Select label="Window" value={view.window} options={Object.keys(choices)} optionLabel={windowName}
      title="Display range in wavenumbers" onChange={view.setWindow} />
    {children}
    <span className="control">Height <ScrubField width={80} label="Spectrum height" unit="px" min={150} max={1000}
      step={1} value={view.height ?? auto} onChange={v => view.setHeight(String(v))} /></span>
    {view.height !== null && <button className="btn quiet" onClick={() => view.setHeight('')}>Auto height</button>}
    <span className="frame-readout" title={gestures}>{view.zoomed ? bounds(view.range) : 'Drag to zoom · pinch or ' + modifier + ' + scroll'}</span>
  </div>
}

type Display = ReturnType<typeof usePmfDisplay>
const MAX_ZOOM = 32
const text = (range: Range) => range.map(v => Math.round(v * 10) / 10).join(',')

/** `range` around a point `at` (0 at the left edge) made `factor` times narrower, kept inside the window. */
function zoomAt([hi, lo]: Range, base: Range, factor: number, at = .5): Range {
  const full = base[0] - base[1]
  const span = Math.min(full, Math.max(full / MAX_ZOOM, (hi - lo) / factor))
  const top = Math.min(base[0], Math.max(base[1] + span, hi - at * (hi - lo) + at * span))
  return [top, top - span]
}
/** The whole window is no zoom at all. */
const zoomText = (range: Range, base: Range) => range[0] >= base[0] - .5 && range[1] <= base[1] + .5 ? '' : text(range)

/** The way back out, on the plot itself: the rest of the tools may sit in a closed side panel. */
export function PmfZoomButtons({ view }: { view: Display }) {
  if (!view.zoomed) return null
  const step = (factor: number) => {
    const next = zoomAt(view.range, view.base, factor)
    if (allowed(...next, view.base)) view.setZoom(zoomText(next, view.base))
  }
  return <div className="pmf-zoom" data-export="skip" title={gestures}>
    <span>{bounds(view.range)}</span>
    <span className="spectrum-zoom" role="group" aria-label="Zoom">
      <button type="button" className="btn quiet" aria-label="Zoom spectrum out" onClick={() => step(.5)}>−</button>
      <button type="button" className="btn quiet" aria-label="Zoom spectrum in"
        disabled={(view.range[0] - view.range[1]) * MAX_ZOOM <= view.base[0] - view.base[1] + 1} onClick={() => step(2)}>+</button>
      <button type="button" className="btn quiet" onClick={() => view.setZoom('')}>Reset zoom</button>
    </span>
  </div>
}

/** Keep the spectrum renderer's existing hit area and readout. A drag previews its range, Shift-drag pans, pinch or
 * Ctrl/⌘ + scroll zooms at the pointer (a plain scroll still moves the page), and a double-click resets. */
export function SpectrumZoom({ x, iw, ih, view }: {
  x: ScaleLinear<number, number>; iw: number; ih: number; view: Display
}) {
  const group = useRef<SVGGElement>(null)
  const brush = useRegionBrush({ tool: 'range', width: iw, height: ih, shape: null, onEnd: s => {
    if (s?.kind !== 'range' || Math.abs(s.x1 - s.x0) < 5) return
    const hi = Math.round(x.invert(Math.min(s.x0, s.x1)))
    const lo = Math.round(x.invert(Math.max(s.x0, s.x1)))
    if (allowed(hi, lo, view.base)) view.setZoom([hi, lo].join(','))
  } })
  const latest = useRef({ view, brush, iw })
  latest.current = { view, brush, iw }
  useLayoutEffect(() => {
    const el = group.current!, svg = el.ownerSVGElement!
    const onPlot = (e: Event) => e.target instanceof SVGRectElement && e.target.getAttribute('fill') === 'transparent'
    // the exact range between two wheel events, before the plot has redrawn
    let range: Range | null = null, timer = 0
    const settle = () => {
      clearTimeout(timer)
      const { view } = latest.current
      // a reset or a new window since the last event wins
      if (range && view.moving()) view.setZoom(zoomText(range, view.base))
      range = null
    }
    const show = (next: Range) => {
      const { view } = latest.current
      if (!allowed(...next, view.base)) return
      range = next
      view.preview(zoomText(next, view.base))
    }
    const wheel = (e: WheelEvent) => {
      if (!(e.ctrlKey || e.metaKey) || !onPlot(e)) return
      e.preventDefault()
      const { view, iw, brush } = latest.current
      if (brush.dragging() || iw <= 0) return
      const delta = -e.deltaY * (e.deltaMode === 1 ? .05 : .002) * (e.ctrlKey ? 10 : 1)
      show(zoomAt((view.moving() && range) || view.range, view.base, 2 ** delta, Math.max(0, Math.min(1, pointer(e, el)[0] / iw))))
      clearTimeout(timer)
      timer = window.setTimeout(settle, 250)
    }
    const pan = (e: PointerEvent) => {
      const { view: { range: [hi, lo], base }, iw } = latest.current
      const from = e.clientX, id = e.pointerId, scale = (hi - lo) / iw
      e.preventDefault()
      const go = (ev: PointerEvent) => {
        if (ev.pointerId !== id) return
        const top = Math.min(base[0], Math.max(base[1] + hi - lo, hi + (ev.clientX - from) * scale))
        show([top, top - hi + lo])
      }
      const end = (ev: PointerEvent) => {
        if (ev.pointerId !== id) return
        window.removeEventListener('pointermove', go)
        window.removeEventListener('pointerup', end)
        window.removeEventListener('pointercancel', end)
        settle()
      }
      window.addEventListener('pointermove', go)
      window.addEventListener('pointerup', end)
      window.addEventListener('pointercancel', end)
    }
    const start = (e: PointerEvent) => {
      if (!onPlot(e)) return
      const { view, brush } = latest.current
      if (e.shiftKey && view.zoomed && e.isPrimary && e.button === 0) pan(e)
      else brush.onPointerDown(e, el)
    }
    const reset = (e: MouseEvent) => { if (onPlot(e) && latest.current.view.zoomed) latest.current.view.setZoom('') }
    svg.addEventListener('pointerdown', start)
    svg.addEventListener('dblclick', reset)
    // React's own wheel listener is passive and could not keep the page from zooming
    svg.addEventListener('wheel', wheel, { passive: false })
    return () => {
      settle()
      svg.removeEventListener('pointerdown', start)
      svg.removeEventListener('dblclick', reset)
      svg.removeEventListener('wheel', wheel)
    }
  }, [])
  return <g ref={group} data-spectrum-zoom="">{brush.layer}</g>
}

/** Keep the card and its expanded copy in sync. Hidden traces never alter the fit. Pass `link` to share the hovered
 * trace with a chart beside the spectrum. */
export function useSpectrumLegend(key: string, series: { id: string; color: string; dash?: string }[],
  link?: [string | null, (id: string | null) => void]) {
  const own = useState<string | null>(null)
  const [hover, setHover] = link ?? own
  const [raw, set] = useSearchParam<string>(key + '.hidden', '')
  const hidden = new Set(raw.split('|').filter(Boolean))
  const lg = useLegend(undefined, { external: Object.fromEntries(series.map(({ id }) => [id, {
    shown: !hidden.has(id), toggle: () => set([...toggleIn(hidden, id)].join('|')),
  }])) })
  const visible = (s: { id: string }) => !hidden.has(s.id)
  const active = series.some(s => s.id === hover && visible(s)) ? hover : null
  const legend = <Legend group={false} items={series.map(s => ({
    label: s.id, color: s.color, shape: s.dash ? 'dash' : 'line',
  }))} {...lg.props} highlighted={active} onHover={setHover}>
    {series.some(s => !visible(s)) && <button className="btn quiet" onClick={() => set('')}>Show all traces</button>}
  </Legend>
  return { legend, visible, dim: (id: string) => active === null || active === id ? 1 : .15 }
}
