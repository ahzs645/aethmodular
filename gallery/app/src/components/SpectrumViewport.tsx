import { createContext, forwardRef, useCallback, useContext, useLayoutEffect, useMemo, useRef, useState, type ReactNode } from 'react'
import { PmfSpectrumTools } from './PmfSpectrumTools'
import { Dialog } from '@/components/Dialog'
import { Segmented } from '@/components/Controls'
import { PlusIcon } from '@/components/Icons'
import { ScrubField } from '@/components/ScrubField'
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
  const modes = ranges.map(({ key, lo, hi, name }): 'Off' | 'Highlight' | 'Exclude' => {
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
  const [fit, setFit] = useSearchParam<'scroll' | 'screen'>(id + '.fit', pmf(id) ? 'screen' : 'scroll', ['scroll', 'screen'] as const)
  const [shade, setShade] = useSearchParam<'on' | 'off'>(id + '.gap', pmf(id) ? 'on' : 'off', ['off', 'on'])
  const narrow = useNarrowScreen()
  const bands = useMemo(() => selection(raw), [raw])
  return { raw, bands, setRaw, shade, setShade, fit, setFit, narrow, scroll: narrow && fit === 'scroll' }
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

export type Range = [number, number]
const full: Range = [4000, 500]
const modes = ['Off', 'Highlight', 'Exclude'] as const
const pmf = (id: string) => id === 'fixedprofiles' || id === 'sitepmf' || id === 'networkpmf'
const overlaps = (a: number, b: number, [high, low]: Range) => a < high && b > low
const normalize = (a: number, b: number): Range => [Math.max(a, b), Math.min(a, b)]
const display = (v: number) => String(Math.round(v * 100) / 100)
const presets = [
  { label: 'Analog mask', keys: ['aboveCH', 'co2'] },
  { label: '1 Oct mask', keys: ['aboveCH', 'co2', 'ptfe', 'belowOct1'] },
]
/** Regions of one chart that fall in the windows it draws, for the count on its button. */
export const activeBands = (raw: string, ranges: Range[]) => {
  const { highlight, exclude } = selection(raw)
  return [...highlight, ...exclude].filter(b => ranges.some(r => overlaps(b.lo, b.hi, r))).length
}

/** The one way into a spectrum's bands and regions, with how many are on. */
export const RegionButton = forwardRef<HTMLButtonElement, { count: number; onClick: () => void }>(({ count, onClick }, ref) =>
  <button ref={ref} type="button" className="btn spectrum-regions" data-export="skip" aria-label="Spectral regions" aria-haspopup="dialog"
    title="Mark, name or hide bands of the spectrum" onClick={onClick}><PlusIcon /> Regions{count > 0 && ' (' + count + ')'}</button>)

/** The common bands of one chart: off, highlighted, or excluded. The caller decides when a choice takes effect. */
export function BandLibrary({ value, onChange, ranges, custom = false, gap }: {
  value: string; onChange: (value: string) => void; ranges: Range[]
  /** offer a typed range too, where the chart has no named regions of its own */
  custom?: boolean
  /** channels a fit left out: no typed range may lie inside them */
  gap?: Range
}) {
  const bands = useMemo(() => selection(value), [value])
  const visible = (lo: number, hi: number) => ranges.some(r => overlaps(lo, hi, r))
  const low = Math.min(...ranges.map(r => r[1])), high = Math.max(...ranges.map(r => r[0]))
  const carbonyl = low <= 1650 && high >= 1780
  const [start, setStart] = useState(carbonyl ? 1780 : high)
  const [end, setEnd] = useState(carbonyl ? 1650 : low)
  const hi = Math.max(start, end), lo = Math.min(start, end)
  const [typing, setTyping] = useState(false)
  const valid = hi > lo && visible(lo, hi) && !(gap && lo >= gap[1] && hi <= gap[0])
  const change = (key: string, mode: typeof modes[number]) => {
    const next = new Map(bands.ranges.map((r, i) => [r.key, bands.modes[i]]))
    next.set(key, mode)
    onChange(Array.from(next).flatMap(([id, value]) =>
      value === 'Off' ? [] : [value === 'Exclude' ? '-' + id : id]).join(','))
  }
  const add = (mode: 'Highlight' | 'Exclude') => {
    const match = bands.ranges.find(r => r.lo === lo && r.hi === hi)
    change(match?.key ?? lo + ':' + hi, mode)
    setTyping(false)
  }
  const active = bands.highlight.length + bands.exclude.length
  const rows = bands.ranges.flatMap((band, i) => visible(band.lo, band.hi) ? [{ ...band, mode: bands.modes[i] }] : [])
  const outside = active - rows.filter(r => r.mode !== 'Off').length
  return <>
    <div className="spectrum-presets">
      {presets.map(({ label, keys }) => {
        const applicable = LIBRARY.filter(b => keys.includes(b.key) && visible(b.lo, b.hi))
        return !!applicable.length && <button key={label} type="button" className="btn"
          title={'Hide ' + applicable.map(b => b.name).join(', ')}
          onClick={() => onChange(applicable.map(b => '-' + b.key).join(','))}>{label}</button>
      })}
      {custom && <button type="button" className="btn" aria-expanded={typing} onClick={() => setTyping(v => !v)}>Custom range</button>}
      <button type="button" className="btn quiet" disabled={!active} onClick={() => onChange('')}>Clear bands</button>
    </div>
    {typing && <div className="spectrum-presets spectrum-custom">
      <label>From <ScrubField label="First wavenumber" value={start} min={low} max={high} step={.1} onChange={setStart} /></label>
      <label>To <ScrubField label="Second wavenumber" value={end} min={low} max={high} step={.1} onChange={setEnd} /></label>
      <span>cm⁻¹</span>
      <button type="button" className="btn" disabled={!valid} onClick={() => add('Highlight')}>Highlight</button>
      <button type="button" className="btn" disabled={!valid} onClick={() => add('Exclude')}>Exclude</button>
    </div>}
    <div className="spectrum-library">
      {rows.map(({ key, name, lo, hi, mode }) => <div className="spectrum-region" key={key}>
        <span>{name} <small>{lo}–{hi} cm⁻¹</small></span>
        <Segmented title={name + ' ' + lo + '–' + hi + ' cm⁻¹'} value={mode} options={modes} onChange={v => change(key, v)} />
      </div>)}
    </div>
    {!!outside && <p>{outside} selections outside this window. Clear bands resets them too.</p>}
  </>
}

/** The PMF spectra's dialog: bands only, applied as they are picked, with the switch for the unfitted gap.
 * Every other spectrum edits its bands and named regions together (components/SpectrumRegionEditor). */
function RegionEditor({ id, ranges, close, target }: { id: string; ranges: Range[]; close: () => void; target: Element | null }) {
  const { raw, setRaw, shade, setShade } = useSpectralSelection(id)
  const low = Math.min(...ranges.map(r => r[1])), high = Math.max(...ranges.map(r => r[0]))
  return <Dialog label="Spectral regions" className="eq-dialog spectrum-editor" onClose={close} initialFocus="button" portalTarget={target}>
    <header><strong>Spectral regions</strong><button type="button" className="btn" onClick={close}>Done</button></header>
    <div className="eq-dialog-body">
      <p>{display(high)}–{display(low)} cm⁻¹. Highlight shades a band. Exclude hides its trace. Both leave the fit unchanged.</p>
      {ranges.some(r => overlaps(2300, 2500, r)) && <div className="spectrum-gap">
        <label><input type="checkbox" checked={shade === 'on'} onChange={e => setShade(e.target.checked ? 'on' : 'off')} /> Shade the PMF gap</label>
        <span>2300–2500 cm⁻¹ has no fitted channels. The line stops there.</span>
      </div>}
      <BandLibrary value={raw} onChange={setRaw} ranges={ranges} custom gap={[2500, 2300]} />
    </div>
  </Dialog>
}

/** PMF spectra get their whole row of tools here. The other spectra bring their own (SpectrumTools), and need only the phone fit. */
function SpectrumControls({ id, ranges, inline = false, expanded = false, auto = 330 }: { id: string; ranges: Range[]; inline?: boolean; expanded?: boolean; auto?: number }) {
  const { raw, narrow, scroll, setFit } = useSpectralSelection(id)
  const [open, setOpen] = useState(false)
  const ref = useRef<HTMLButtonElement>(null)
  const active = activeBands(raw, ranges)
  const fit = narrow && <button type="button" className="btn spectrum-fit" data-export="skip" onClick={() => setFit(scroll ? 'screen' : 'scroll')}>
      {scroll ? 'Fit to screen' : 'Scroll view'}
    </button>
  const controls = pmf(id) ? <PmfSpectrumTools id={id} expanded={expanded} auto={auto}>
    {fit}
    <RegionButton ref={ref} count={active} onClick={() => setOpen(true)} />
    {open && <RegionEditor id={id} ranges={ranges} close={() => setOpen(false)} target={ref.current?.closest('dialog') ?? null} />}
  </PmfSpectrumTools> : fit
  const slot = useInFrameControls(!inline && !!controls, controls)
  if (!controls) return null
  return !inline && slot.inFrame ? slot.node : <div className="spectrum-inline">{controls}</div>
}

// All plots in this frame share one editor and URL. Track only the windows currently drawn.
const Frame = createContext<{ id: string; expanded: boolean; register: (range: Range, auto?: number) => () => void } | null>(null)
const Inside = createContext(false)
export function SpectrumFrame({ id, children, inline = false, expanded = false }: { id: string; children: ReactNode; inline?: boolean; expanded?: boolean }) {
  const [plots, setPlots] = useState<{ range: Range; auto?: number }[]>([])
  const register = useCallback((range: Range, auto?: number) => {
    setPlots(old => [...old, { range, auto }])
    return () => setPlots(old => old.filter(r => r.range !== range))
  }, [])
  const frame = useMemo(() => ({ id, expanded, register }), [id, expanded, register])
  return <Frame.Provider value={frame}>
    {plots.length > 0 && <SpectrumControls id={id} ranges={plots.map(p => p.range)} inline={inline} expanded={expanded} auto={plots[0].auto} />}
    {children}
  </Frame.Provider>
}

export function ExpandedSpectrumFrame({ children }: { children: ReactNode }) {
  const parent = useContext(Frame)
  return <Inside.Provider value={false}>
    <SpectrumFrame id={parent?.id ?? 'spectrum'} inline expanded>{children}</SpectrumFrame>
  </Inside.Provider>
}

export function SpectrumViewport({ children, standalone, scroll, range = full, auto }: {
  children: ReactNode; standalone?: string; scroll: boolean; range?: Range; auto?: number
}) {
  const frame = useContext(Frame)
  const nested = useContext(Inside) && !standalone
  const register = !standalone && !nested ? frame?.register : undefined
  const [hi, lo] = normalize(...range)
  useLayoutEffect(() => register?.([hi, lo], auto), [register, hi, lo, auto])
  const id = standalone ?? frame?.id ?? 'spectrum'
  if (nested) return <>{children}</>
  return <>
    {(!frame || standalone) && <SpectrumControls id={id} inline ranges={[[hi, lo]]} />}
    <div className="spectrum-viewport chart-scroll" data-scroll={scroll || undefined} role={scroll ? 'region' : undefined}
      aria-label={scroll ? 'Spectrum, scroll horizontally' : undefined} tabIndex={scroll ? 0 : undefined}>
      <div className="spectrum-canvas"><Inside.Provider value={true}>{children}</Inside.Provider></div>
    </div>
  </>
}

export function useSpectrumFrame() {
  return useContext(Frame)
}

export function usePlotSelection() {
  return useSpectralSelection(useContext(Frame)?.id ?? 'spectrum')
}
