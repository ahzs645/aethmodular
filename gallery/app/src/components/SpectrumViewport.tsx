import { createContext, useCallback, useContext, useLayoutEffect, useMemo, useState, type ReactNode } from 'react'
import type { ScaleLinear } from 'd3'
import { SpectralRegions, type Region } from '@/components/SpectralRegions'
import { useNarrowScreen } from '@/hooks/useMediaQuery'
import { useInFrameControls } from '@/lib/frameControls'
import { INK, SPECTRAL_REGION } from '@/lib/theme'
import { useSearchParam } from '@/lib/url'

// Display windows from the gallery's analog masks, Ethiopia organic-band profiles and 9 Oct annotations.
// Each interval is explicit because different studies use different PTFE and carbonyl windows.
const LIBRARY = [
  { key: 'aboveCH', name: 'Above C–H', ...SPECTRAL_REGION.aboveCH },
  { key: 'oh', name: 'O–H', lo: 3050, hi: 3500 },
  { key: 'ch', name: 'C–H', lo: 2800, hi: 3000 },
  { key: 'co2', name: 'CO₂', ...SPECTRAL_REGION.co2 },
  { key: 'carbonyl', name: 'C=O', lo: 1650, hi: 1780 },
  { key: 'aromatic', name: 'Aromatic', lo: 1580, hi: 1620 },
  { key: 'ammonium', name: 'NH₄⁺', lo: 1400, hi: 1430 },
  { key: 'ptfe', name: 'PTFE C–F', ...SPECTRAL_REGION.ptfe },
  { key: 'sulfate3', name: 'SO₄ ν3', lo: 1080, hi: 1140 },
  { key: 'silicate', name: 'Si–O', lo: 1000, hi: 1060 },
  { key: 'sulfate4', name: 'SO₄ ν4', lo: 600, hi: 640 },
  { key: 'belowOct1', name: 'Below 600', ...SPECTRAL_REGION.belowOct1 },
]

function selection(value: string) {
  const picks = new Set(value.split(','))
  const highlight: Region[] = [], exclude: Region[] = []
  const ranges = [...LIBRARY]
  for (const token of picks) {
    const key = token.replace(/^-/, '')
    if (!/^\d+(?:\.\d+)?:\d+(?:\.\d+)?$/.test(key)) continue
    const [lo, hi] = key.split(':').map(Number)
    if (!(lo > 0 && hi > lo && Number.isFinite(hi)) || ranges.some(r => r.key === key)) continue
    ranges.push({ key, name: 'Custom', lo, hi })
  }
  const modes = ranges.map(({ key, lo, hi, name }) => {
    const label = name + ' ' + lo + '–' + hi + ' cm⁻¹'
    if (picks.has('-' + key)) {
      exclude.push({ lo, hi, label, hatch: true })
      return 'Exclude'
    }
    if (picks.has(key)) {
      highlight.push({ lo, hi, label, fill: INK.accent })
      return 'Highlight'
    }
    return 'Off'
  })
  const hidden = (wn: number) => exclude.some((r) => wn >= r.lo && wn <= r.hi)
  return { highlight, exclude, ranges, modes, hidden }
}

export type SpectralSelection = ReturnType<typeof selection>
export function useSpectralSelection(id: string) {
  const [raw, setRaw] = useSearchParam<string>(id + '.regions', '')
  const [fit, setFit] = useSearchParam<'scroll' | 'screen'>(id + '.fit', 'scroll', ['scroll', 'screen'] as const)
  const narrow = useNarrowScreen()
  const bands = useMemo(() => selection(raw), [raw])
  return { bands, setRaw, fit, setFit, narrow, scroll: narrow && fit === 'scroll' }
}

export function SpectrumShading({ bands, x, height }: { bands: SpectralSelection; x: ScaleLinear<number, number>; height: number }) {
  return <>
    {!!bands.highlight.length && <g opacity={0.16} data-spectrum-highlight="">
      <SpectralRegions x={x} height={height} regions={bands.highlight} />
    </g>}
    {!!bands.exclude.length && <g data-spectrum-exclude="">
      <SpectralRegions x={x} height={height} regions={bands.exclude} />
    </g>}
  </>
}

function CustomRange({ add }: { add: (lo: number, hi: number, exclude: boolean) => void }) {
  const [start, setStart] = useState('')
  const [end, setEnd] = useState('')
  const lo = Math.min(+start, +end), hi = Math.max(+start, +end)
  const valid = lo > 0 && hi > lo && Number.isFinite(hi)
  return <details className="spectrum-custom">
    <summary>Custom range</summary>
    <div className="spectrum-presets">
      <input className="select" aria-label="First wavenumber" type="number" inputMode="decimal" min="0" step="any"
        placeholder="From" value={start} onChange={e => setStart(e.target.value)} />
      <input className="select" aria-label="Second wavenumber" type="number" inputMode="decimal" min="0" step="any"
        placeholder="To" value={end} onChange={e => setEnd(e.target.value)} /> cm⁻¹
      <button type="button" className="btn" disabled={!valid} onClick={() => add(lo, hi, false)}>Highlight</button>
      <button type="button" className="btn" disabled={!valid} onClick={() => add(lo, hi, true)}>Exclude</button>
    </div>
  </details>
}

function SpectrumControls({ id, inline = false }: { id: string; inline?: boolean }) {
  const { bands, setRaw, narrow, scroll, setFit } = useSpectralSelection(id)
  const active = bands.highlight.length + bands.exclude.length
  const change = (key: string, mode: string) => {
    const next = new Map(bands.ranges.map((r, i) => [r.key, bands.modes[i]]))
    next.set(key, mode)
    setRaw(Array.from(next).flatMap(([id, value]) =>
      value === 'Off' ? [] : [value === 'Exclude' ? '-' + id : id]).join(','))
  }
  const add = (lo: number, hi: number, exclude: boolean) => {
    const match = bands.ranges.find(r => r.lo === lo && r.hi === hi)
    change(match?.key ?? lo + ':' + hi, exclude ? 'Exclude' : 'Highlight')
  }
  const tools = <>
    {narrow && <button type="button" className="btn spectrum-fit" data-export="skip" onClick={() => setFit(scroll ? 'screen' : 'scroll')}>
      {scroll ? 'Fit to screen' : 'Scroll view'}
    </button>}
    <details className="spectrum-regions" data-export="skip">
      <summary>Spectral regions{active > 0 && ' (' + active + ')'}</summary>
      <div className="spectrum-presets">
        <button type="button" className="btn" onClick={() => setRaw('-aboveCH,-co2')}>Analog mask</button>
        <button type="button" className="btn" onClick={() => setRaw('-aboveCH,-co2,-ptfe,-belowOct1')}>1 Oct mask</button>
        <button type="button" className="btn quiet" disabled={!active} onClick={() => setRaw('')}>Clear regions</button>
      </div>
      <p>Blue highlights a band. Hatching marks a gap in the displayed traces. Only bands in the current range appear. These choices leave the analysis unchanged.</p>
      <div className="spectrum-library">
        {bands.ranges.map(({ key, name, lo, hi }, i) => <label key={key}>
          <span>{name} <small>{lo}–{hi} cm⁻¹</small></span>
          <select className="select" value={bands.modes[i]} onChange={(e) => change(key, e.target.value)}>
            <option>Off</option><option>Highlight</option><option>Exclude</option>
          </select>
        </label>)}
      </div>
      <CustomRange add={add} />
    </details>
  </>
  const slot = useInFrameControls(!inline, tools)
  return !inline && slot.inFrame ? slot.node : <div className="spectrum-inline">{tools}</div>
}

// Only charts with spectra claim a control row. All facets in one chart share the controls and URL.
const Frame = createContext<{ id: string; register: () => () => void } | null>(null)
export function SpectrumFrame({ id, children }: { id: string; children: ReactNode }) {
  const [count, setCount] = useState(0)
  const register = useCallback(() => {
    setCount(n => n + 1)
    return () => setCount(n => n - 1)
  }, [])
  const frame = useMemo(() => ({ id, register }), [id, register])
  return <Frame.Provider value={frame}>
    {count > 0 && <SpectrumControls id={id} />}
    {children}
  </Frame.Provider>
}

const Inside = createContext(false)
export function SpectrumViewport({ children, standalone, scroll }: { children: ReactNode; standalone?: string; scroll: boolean }) {
  const frame = useContext(Frame)
  const nested = useContext(Inside) && !standalone
  const register = !standalone && !nested ? frame?.register : undefined
  useLayoutEffect(() => register?.(), [register])
  const id = standalone ?? frame?.id ?? 'spectrum'
  if (nested) return <>{children}</>
  return <>
    {(!frame || standalone) && <SpectrumControls id={id} inline />}
    <div className="spectrum-viewport chart-scroll" data-scroll={scroll || undefined} role={scroll ? 'region' : undefined}
      aria-label={scroll ? 'Spectrum, scroll horizontally' : undefined} tabIndex={scroll ? 0 : undefined}>
      <div className="spectrum-canvas"><Inside.Provider value={true}>{children}</Inside.Provider></div>
    </div>
  </>
}

export function usePlotSelection() {
  return useSpectralSelection(useContext(Frame)?.id ?? 'spectrum')
}
