import { useLayoutEffect, useRef, type ReactNode } from 'react'
import type { ScaleLinear } from 'd3'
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
const bounds = (range: Range) => range.join('–') + ' cm⁻¹'
const windowName = (key: string) => (/^\d/.test(key) ? '' : key + ' · ') + bounds(choices[key])

/** The profile dialog of the network view keeps its own window: it shows other libraries than Fixed profiles does.
 * The charts on the Fixed profiles page share theirs. */
const displayKey = (id: string) => id === 'networkpmf' ? 'networkpmf' : 'fixed'

export function usePmfDisplay(id: string, expanded: boolean) {
  const [window, change] = useSearchParam<string>(displayKey(id) + '.window', 'Full spectrum', Object.keys(choices))
  const [zoom, setZoom] = useSearchParam<string>(displayKey(id) + '.zoom', '')
  const [height, setHeight] = useSearchParam<string>(id + (expanded ? '.expandedHeight' : '.plotHeight'), '')
  const [hi, lo] = zoom.split(',').map(Number)
  const base = choices[window]
  const zoomed = hi <= base[0] && lo >= base[1] && hi - lo >= 5 && (hi > 2500 || lo < 2300)
  const range: Range = zoomed ? [hi, lo] : base
  const size = Number(height)
  return { range, window, setWindow: (v: string) => { change(v); setZoom('') }, zoomed, setZoom,
    height: size >= 150 && size <= 1000 ? size : null, setHeight }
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
    {view.zoomed ? <>
      <span className="frame-readout">{bounds(view.range)}</span>
      <button className="btn" onClick={() => view.setZoom('')}>Reset zoom</button>
    </> : <span className="frame-readout">Drag across the plot to zoom</span>}
  </div>
}

/** Keep the spectrum renderer's existing hit area and readout. The brush only previews a drag. */
export function SpectrumZoom({ x, iw, ih, change }: {
  x: ScaleLinear<number, number>; iw: number; ih: number; change: (zoom: string) => void
}) {
  const group = useRef<SVGGElement>(null)
  const brush = useRegionBrush({ tool: 'range', width: iw, height: ih, shape: null, onEnd: s => {
    if (s?.kind !== 'range' || Math.abs(s.x1 - s.x0) < 5) return
    const hi = Math.round(x.invert(Math.min(s.x0, s.x1)))
    const lo = Math.round(x.invert(Math.max(s.x0, s.x1)))
    if (hi - lo >= 5 && (hi > 2500 || lo < 2300)) change([hi, lo].join(','))
  } })
  useLayoutEffect(() => {
    const el = group.current!, svg = el.ownerSVGElement!
    const start = (e: PointerEvent) => {
      if (e.target instanceof SVGRectElement && e.target.getAttribute('fill') === 'transparent')
        brush.onPointerDown(e, el)
    }
    svg.addEventListener('pointerdown', start)
    return () => svg.removeEventListener('pointerdown', start)
  }, [brush.onPointerDown])
  return <g ref={group} data-spectrum-zoom="">{brush.layer}</g>
}

/** Keep the card and its expanded copy in sync. Hidden traces never alter the fit. */
export function useSpectrumLegend(key: string, series: { id: string; color: string; dash?: string }[]) {
  const [raw, set] = useSearchParam<string>(key + '.hidden', '')
  const hidden = new Set(raw.split('|').filter(Boolean))
  const lg = useLegend(undefined, { external: Object.fromEntries(series.map(({ id }) => [id, {
    shown: !hidden.has(id), toggle: () => set([...toggleIn(hidden, id)].join('|')),
  }])) })
  const visible = (s: { id: string }) => !hidden.has(s.id)
  const legend = <Legend group={false} items={series.map(s => ({
    label: s.id, color: s.color, shape: s.dash ? 'dash' : 'line',
  }))} {...lg.props}>
    {series.some(s => !visible(s)) && <button className="btn quiet" onClick={() => set('')}>Show all traces</button>}
  </Legend>
  return { legend, visible, dim: lg.dim }
}
