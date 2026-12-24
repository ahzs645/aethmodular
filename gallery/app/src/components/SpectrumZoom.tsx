import { createContext, useContext, useEffect, useMemo, useRef, useState, type ReactNode } from 'react'
import { pointer } from 'd3'
import { Combobox } from '@/components/Combobox'
import { Segmented } from '@/components/Controls'
import type { Region } from '@/components/SpectralRegions'
import { SpectrumRegionEditor } from '@/components/SpectrumRegionEditor'
import { activeBands, RegionButton, useSpectralSelection, useSpectrumFrame } from '@/components/SpectrumViewport'
import { BRUSH_STYLE } from '@/lib/brush'
import { fmt } from '@/lib/format'
import { bandKey, spectrumRanges, type BandDisplay } from '@/lib/spectra'
import { decodeRegions, encodeRegions, type RegionSettings } from '@/lib/spectrumRegions'
import { INK } from '@/lib/theme'
import { useSearchParam } from '@/lib/url'

/** Fullscreen spectra stay wide, including on a tall monitor. Small screens can still
 * shrink the plot to fit the legend and measurements. Inline sizes belong to the caller. */
export const spectrumHeight = (width: number) => Math.max(245, Math.min(440, Math.round(width / 3)))

const MAX_ZOOM = 32
const clamp = (v: number, max = 1) => Math.max(0, Math.min(max, v))
function rangeLabel(high: number, low: number) {
  const digits = high - low < 50 && (!Number.isInteger(high) || !Number.isInteger(low)) ? 1 : 0
  return fmt(high, digits) + '–' + fmt(low, digits) + ' cm⁻¹'
}
type View = { high: number; low: number; start: number; span: number } | null
type RangeSetting = [string, (key: string) => void]
type BandSetting = [BandDisplay, (value: BandDisplay) => void]
type SpectrumOptions = { range?: RangeSetting; marks?: readonly Region[]; group?: string; display?: BandSetting }
const NO_MARKS: readonly Region[] = []
function useView(range?: RangeSetting, display?: BandSetting) {
  const local = useState('full')
  const [view, setView] = useState<View>(null)
  const bands = useState<BandDisplay>('shaded')
  const [preset, setPreset] = range ?? local
  useEffect(() => { setView(null) }, [preset])
  return { view, setView, preset, setPreset, display: display ?? bands }
}
const ZoomContext = createContext<ReturnType<typeof useView> | null>(null)

/** A comparison and its expanded panels share a window, independent of their pixel widths. */
export function LinkedSpectra({ children, range, display }: { children: ReactNode; range?: RangeSetting; display?: BandSetting }) {
  const state = useView(range, display)
  return <ZoomContext.Provider value={state}>{children}</ZoomContext.Provider>
}

/** Fractions measured from the high-wavenumber (left) edge of the current preset.
 * Keep the selected channels through a resize, and constrain both edges to the preset. */
export function useSpectrumZoom(sourceHigh: number, sourceLow: number, { range, marks: chart = NO_MARKS, group, display }: SpectrumOptions = {}) {
  const local = useView(range, display)
  const shared = useContext(ZoomContext)
  const { view, setView, preset, setPreset, display: [mode, setMode] } = shared ?? local
  const [encoded, setEncoded] = useSearchParam<string>('ftir.regions', '')
  const settings = useMemo(() => decodeRegions(encoded), [encoded])
  const custom = useMemo(() => settings.regions.filter(r => r.visible && r.hi > sourceLow && r.lo < sourceHigh), [settings, sourceHigh, sourceLow])
  const marks = useMemo(() => [...(settings.builtins ? chart : []), ...custom], [settings, chart, custom])
  const ranges = useMemo(() => spectrumRanges(sourceHigh, sourceLow, marks, group), [sourceHigh, sourceLow, marks, group])
  const { high, low, key } = ranges.find(r => r.key === preset) ?? ranges[0]
  useEffect(() => {
    if (!shared && view && (view.high !== high || view.low !== low)) setView(null)
  }, [shared, view, high, low, setView])
  const current = (v: View) => v && v.high === high && v.low === low ? v : { start: 0, span: 1 }
  const { start, span } = current(view)
  const bounded = (left: number, size: number) => {
    if (size >= 1 - Number.EPSILON) return null
    const span = Math.max(1 / MAX_ZOOM, size)
    return { high, low, start: clamp(left, 1 - span), span }
  }
  const scaleBy = (factor: number, anchor = 0.5) => setView(prev => {
    const v = current(prev)
    const size = Math.max(1 / MAX_ZOOM, v.span / factor)
    return bounded(v.start + anchor * (v.span - size), size)
  })
  const select = (a: number, b: number) => setView(bounded(start + a * span, (b - a) * span))
  const pan = (delta: number) => setView(bounded(start - delta * span, span))
  const hasBands = marks.some(m => m.hi > low && m.lo < high)
  const gaps = marks.length > 0 && mode === 'gaps'
  const inGap = useMemo(() => gaps ? (v: number) => marks.some(m => m.lo <= v && v <= m.hi) : () => false, [gaps, marks])
  // Similarity and baseline comparisons retain their original selection rules at bin edges.
  const customGap = (v: number) => gaps && custom.some(m => m.lo <= v && v <= m.hi)
  const insideBand = (a: number, b: number) => marks.some(m => a <= m.hi && b >= m.lo)
  const choose = (key: string) => {
    const next = ranges.find(r => r.key === key)
    // Selecting a hidden band explicitly requests its trace. No change to the mask.
    if (next && gaps && insideBand(next.high, next.low)) setMode('shaded')
    setView(null)
    setPreset(key)
  }
  const left = high - start * (high - low), right = low + (1 - start - span) * (high - low)
  const apply = (next: RegionSettings) => {
    setEncoded(encodeRegions(next))
    if (next.regions.some(r => r.visible && !custom.some(c => bandKey(c) === bandKey(r)))) setMode('shaded')
    if (preset.startsWith('custom-') && !next.regions.some(r => r.visible && bandKey(r) === preset)) {
      setView(null)
      setPreset('full')
    }
  }
  return {
    high: left, low: right, ranges, preset: key, choose,
    marks, chart, settings, apply, inGap, customGap, hasBands, group: custom.length ? undefined : group,
    mode, setMode, gaps, hidden: gaps && insideBand(left, right),
    k: 1 / span, scaleBy, select, pan, reset: () => setView(null),
  }
}
type Zoom = ReturnType<typeof useSpectrumZoom>

export function SpectrumTools({ zoom, actions, id }: {
  zoom: Zoom; actions?: ReactNode
  /** whose common bands these are, when the plot does not take its frame's */
  id?: string
}) {
  const { high, low, k, scaleBy, reset } = zoom
  const frame = useSpectrumFrame()
  const bands = useSpectralSelection(id ?? frame?.id ?? 'spectrum')
  const full = zoom.ranges[0]
  const [editing, setEditing] = useState(false)
  const zoomIn = useRef<HTMLButtonElement>(null)
  const restore = () => {
    reset()
    // Reset disappears at full range. Keep keyboard focus in the plot's controls.
    requestAnimationFrame(() => zoomIn.current?.focus({ preventScroll: true }))
  }
  return <div className="spectrum-tools" data-export="skip">
    {zoom.ranges.length > 1 && <Combobox label="Range" value={zoom.preset} onChange={zoom.choose} search={false}
      title="Select a wavenumber range. The calculation uses the original channels."
      options={zoom.ranges.map(r => ({ key: r.key, label: r.label, group: r.group, hint: rangeLabel(r.high, r.low) }))} />}
    <span className="spectrum-zoom" role="group" aria-label="Zoom">
      <button type="button" className="btn quiet" aria-label="Zoom spectrum out" title="Zoom out" disabled={k <= 1} onClick={() => scaleBy(0.5)}>−</button>
      <button ref={zoomIn} type="button" className="btn quiet" aria-label="Zoom spectrum in" title="Zoom in" disabled={k >= MAX_ZOOM} onClick={() => scaleBy(2)}>+</button>
      {k > 1 && <button type="button" className="btn quiet" onClick={restore}>Reset zoom</button>}
    </span>
    <span className="spectrum-window" title="Drag across a band to zoom. Shift-drag to pan. Pinch or use Ctrl/⌘ + scroll to zoom at the pointer.">
      {rangeLabel(high, low)}{k > 1 && ' · ' + fmt(k, 1) + '×'}</span>
    <span className="spectrum-hint">{k > 1 ? 'Shift-drag to pan' : 'Drag to zoom'}</span>
    <span className="spectrum-actions">
      <RegionButton count={zoom.settings.regions.length + activeBands(bands.raw, [[full.high, full.low]])} onClick={() => setEditing(true)} />
      {zoom.hasBands && <Segmented label={zoom.group} value={zoom.mode} options={['gaps', 'shaded'] as const}
        onChange={zoom.setMode} optionTitle={v => v === 'gaps' ? 'Hide traces inside the marked bands. Calculations stay the same.' : 'Show traces over the highlighted bands. Calculations stay the same.'} />}
      {actions}
    </span>
    {editing && <SpectrumRegionEditor high={high} low={low} full={full} settings={zoom.settings} chart={zoom.chart} bands={bands.raw}
      onClose={() => setEditing(false)} onApply={(settings, raw) => {
        if (encodeRegions(settings) !== encodeRegions(zoom.settings)) zoom.apply(settings)
        if (raw !== bands.raw) bands.setRaw(raw)
        setEditing(false)
      }} />}
    {zoom.hidden && <span role="status">This range is hidden. Choose Shaded to see the traces.</span>}
  </div>
}

type HitEvent = React.PointerEvent<SVGRectElement>
type Drag = { id: number; from: number; pan: boolean; zoom: Zoom }

// The band previews exactly the range that will be shown, even near an edge at maximum zoom.
function selection(d: Drag, to: number, width: number): [number, number] {
  const size = Math.min(1, Math.max(d.zoom.k / MAX_ZOOM, Math.abs(to - d.from) / width))
  const start = clamp((d.from + to) / (2 * width) - size / 2, 1 - size)
  return [start, start + size]
}

/** Only this layer redraws during a selection, even over hundreds of traces.
 * The plot still owns its hover, keyboard readout and single-click pin. */
export function SpectrumSelection({ zoom, width, height, onMove, onLeave, onClick, onKeyDown, clickable }: {
  zoom: Zoom; width: number; height: number
  onMove?: (e: HitEvent) => void; onLeave?: () => void; onClick?: () => void
  onKeyDown?: React.KeyboardEventHandler<SVGRectElement>; clickable?: boolean
}) {
  const hit = useRef<SVGRectElement>(null)
  const drag = useRef<Drag | null>(null)
  const moved = useRef(false)
  const [band, setBand] = useState<[number, number] | null>(null)
  const px = (e: HitEvent) => clamp(pointer(e, e.currentTarget)[0], width)
  const down = (e: HitEvent) => {
    if (!e.isPrimary || e.button !== 0 || width <= 0) return
    moved.current = false
    drag.current = { id: e.pointerId, from: px(e), pan: e.shiftKey && zoom.k > 1, zoom }
    e.currentTarget.setPointerCapture(e.pointerId)
    if (onKeyDown) onMove?.(e)
  }
  const move = (e: HitEvent) => {
    const d = drag.current
    if (!d) { onMove?.(e); return }
    if (e.pointerId !== d.id) return
    const to = px(e)
    if (!moved.current && Math.abs(to - d.from) < 5) return
    if (!moved.current) onLeave?.()
    moved.current = true
    if (d.pan) d.zoom.pan((to - d.from) / width)
    else setBand(selection(d, to, width))
  }
  const cancel = () => {
    drag.current = null
    setBand(null)
  }
  const up = (e: HitEvent) => {
    const d = drag.current
    if (!d || e.pointerId !== d.id) return
    const to = px(e)
    if (Math.abs(to - d.from) >= 5) {
      moved.current = true
      onLeave?.()
      if (d.pan) d.zoom.pan((to - d.from) / width)
      else d.zoom.select(...selection(d, to, width))
    }
    cancel()
  }
  // React's wheel listener is passive. Only consume trackpad pinch or modified wheel.
  const latest = useRef({ zoom, onLeave })
  latest.current = { zoom, onLeave }
  useEffect(() => {
    const node = hit.current
    if (!node || width <= 0) return
    const wheel = (e: WheelEvent) => {
      if (!(e.ctrlKey || e.metaKey)) return
      e.preventDefault()
      if (drag.current) return
      latest.current.onLeave?.()
      const delta = -e.deltaY * (e.deltaMode === 1 ? 0.05 : 0.002) * (e.ctrlKey ? 10 : 1)
      latest.current.zoom.scaleBy(2 ** delta, clamp(pointer(e, node)[0] / width))
    }
    node.addEventListener('wheel', wheel, { passive: false })
    return () => node.removeEventListener('wheel', wheel)
  }, [width])

  const at = (p: number) => zoom.high - p * (zoom.high - zoom.low)
  return <>
    {band && <g data-export="skip" pointerEvents="none">
      <rect className="spectrum-selection" x={band[0] * width} width={(band[1] - band[0]) * width} height={height}
        fill={BRUSH_STYLE.fill} fillOpacity={BRUSH_STYLE.fillOpacity} stroke={BRUSH_STYLE.fill} />
      <text x={width / 2} y={16} textAnchor="middle" fontSize={12} fontWeight={600}
        stroke={INK.panel} strokeWidth={4} paintOrder="stroke" fill={INK.accent}>{rangeLabel(at(band[0]), at(band[1]))}</text>
    </g>}
    <rect ref={hit} className="spectrum-hit" width={width} height={height} fill="transparent"
      style={{ cursor: clickable ? 'pointer' : 'crosshair' }}
      tabIndex={onKeyDown ? 0 : undefined} aria-label={onKeyDown ? 'Inspect matching wavenumbers with the left and right arrow keys' : undefined}
      onKeyDown={onKeyDown} onBlur={onKeyDown ? onLeave : undefined}
      onPointerDown={down} onPointerMove={move} onPointerUp={up} onPointerCancel={cancel} onLostPointerCapture={cancel}
      onPointerLeave={onLeave} onClick={e => { if (moved.current) e.stopPropagation(); else onClick?.() }} />
  </>
}
