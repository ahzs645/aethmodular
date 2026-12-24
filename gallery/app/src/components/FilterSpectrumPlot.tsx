import { useId, useRef, type ReactNode } from 'react'
import { ExpandedPanel } from '@/components/Panels'
import * as d3 from 'd3'
import { RefLine } from '@/components/RefLines'
import { SpectralRegions } from '@/components/SpectralRegions'
import { SpectrumViewport, SpectrumShading, useSpectralSelection } from '@/components/SpectrumViewport'
import { XAxis, YAxis } from '@/components/Axes'
import { INK, BASELINE_COLOR } from '@/lib/theme'
import { useDimensions } from '@/hooks/useGalleryData'
import type { SpectrumMethod } from '@/lib/filterSpectrum'
import { spectrumHeight, SpectrumSelection, SpectrumTools, useSpectrumZoom } from '@/components/SpectrumZoom'
import { useFullscreenHeight } from '@/lib/chartFit'

const COLOR: Record<string, string> = { get AIRSpec() { return BASELINE_COLOR.AIRSpec }, get VIBES() { return BASELINE_COLOR['VIBES-full-r70'] } }
const NAME: Record<SpectrumMethod, string> = { AIRSpec: 'Spline baseline (AIRSpec)', VIBES: 'VIBES baseline' }
/** any named traces: the archived AIRSpec / VIBES export, or a native analysis's raw and corrected traces */
export interface PlotSpec { series: Partial<Record<string, { wn: number[]; y: ArrayLike<number> }>> }

export function SpectrumModal({ id, onClose, children, title = 'Baseline-corrected spectrum' }: { id: string; onClose: () => void; children: ReactNode; title?: string }) {
  return <ExpandedPanel name={[title, id].filter(Boolean).join(' · ')} onClose={onClose} render={() => children} />
}

/** Absorbance follows the visible measurements. The drawer and the larger view use the same zoom. */
export function SpectrumPlot({ spec, shown, expanded = false, names = NAME, colors = COLOR, dashed = [], plotLabel = 'Baseline-corrected spectrum plot', roundWindow = true, actions }: {
  spec: PlotSpec; shown: string[]; expanded?: boolean; names?: Record<string, string>; colors?: Record<string, string>
  /** traces drawn dashed (a baseline under its spectrum) */
  dashed?: string[]
  plotLabel?: string; roundWindow?: boolean; actions?: ReactNode
}) {
  // a trace still loading (or absent) is skipped rather than drawn
  shown = shown.filter(k => spec.series[k])
  const wrapRef = useRef<HTMLDivElement>(null)
  const { width } = useDimensions(wrapRef)
  const clipId = useId()
  const fullscreen = useFullscreenHeight()
  const { bands, narrow, scroll } = useSpectralSelection('filter-spectrum')
  const W = scroll ? 700 : narrow ? Math.max(120, width) : fullscreen !== null ? width : expanded ? Math.max(280, Math.min(1056, width || 1000)) : Math.min(420, width || 420)
  const m = { top: 10, right: 12, bottom: 44, left: 62 }
  const ih = fullscreen !== null ? Math.min(fullscreen, spectrumHeight(W)) - m.top - m.bottom : expanded ? 300 : 170
  const iw = Math.max(0, W - m.left - m.right), H = ih + m.top + m.bottom
  const wn = shown.flatMap(k => spec.series[k]!.wn)
  // Round bin centres to readable endpoints, without extending either trace.
  const endpoint = (v: number) => roundWindow ? Math.round(v / 25) * 25 : v
  const maxWn = endpoint(d3.max(wn) ?? 4000)
  const minWn = endpoint(d3.min(wn) ?? 1425)
  const zoom = useSpectrumZoom(maxWn, minWn)
  const { high, low } = zoom
  const hidden = (v: number) => zoom.inGap(v) || bands.hidden(v)
  const xs = d3.scaleLinear().domain([high, low]).range([0, iw])
  let lo = Infinity, hi = -Infinity
  const absent: string[] = []
  for (const k of shown) {
    const trace = spec.series[k]!
    let n = 0
    for (let i = 0; i < trace.y.length; i++) {
      const v = trace.y[i]
      if (trace.wn[i] >= low && trace.wn[i] <= high && !hidden(trace.wn[i]) && Number.isFinite(v)) {
        lo = Math.min(lo, v); hi = Math.max(hi, v); n++
      }
    }
    if (!n && !zoom.hidden) absent.push(k)
  }
  if (!Number.isFinite(lo)) { lo = 0; hi = 0 }
  const pad = (hi - lo) * 0.05 || 0.01
  const ys = d3.scaleLinear().domain([lo - pad, hi + pad]).range([ih, 0]).nice()
  const line = (k: string) => {
    const trace = spec.series[k]!
    return d3.line<number>().x((_, i) => xs(trace.wn[i])).y(v => ys(v)).defined((v, i) => Number.isFinite(v) && !hidden(trace.wn[i]))(Array.from(trace.y)) ?? ''
  }

  return <div ref={wrapRef}>
    <SpectrumTools zoom={zoom} actions={actions} id="filter-spectrum" />
    <SpectrumViewport scroll={scroll} standalone="filter-spectrum" range={[high, low]}>
    <svg aria-label={plotLabel} viewBox={`0 0 ${W} ${H}`} width={W} style={{ display: 'block' }}>
      <defs><clipPath id={clipId}><rect width={iw} height={ih} /></clipPath></defs>
      <g transform={`translate(${m.left},${m.top})`}>
        <SpectralRegions x={xs} height={ih} regions={zoom.marks} gaps={zoom.gaps} />
        <SpectrumShading bands={bands} x={xs} height={ih} />
        <YAxis scale={ys} x={0} label="absorbance" gridWidth={iw} tickCount={4} labelX={-50} format={(v: number) => d3.format('~g')(v)} />
        <XAxis scale={xs} y={ih} label="wavenumber (cm⁻¹)" tickCount={6} labelDy={36} />
        <g clipPath={`url(#${clipId})`}>
          {ys.domain()[0] < 0 && ys.domain()[1] > 0 && <RefLine orient="h" at={ys(0)} from={0} to={iw} />}
          {shown.map(k => <path key={k} aria-label={`${names[k] ?? k} spectrum`} d={line(k)} fill="none" stroke={colors[k] ?? INK.text}
            strokeWidth={dashed.includes(k) ? 1.2 : 1.4} strokeDasharray={dashed.includes(k) ? '5 3' : undefined} strokeOpacity={shown.length > 1 ? 0.85 : 1} />)}
        </g>
        <SpectrumSelection zoom={zoom} width={iw} height={ih} />
      </g>
    </svg></SpectrumViewport>
    {absent.map(k => <p key={k} style={{ fontSize: 11, color: INK.muted }}>{names[k] ?? k} has no visible measurements in this window.</p>)}
  </div>
}
