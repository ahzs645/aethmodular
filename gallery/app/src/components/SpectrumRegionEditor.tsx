import { useRef, useState } from 'react'
import { scaleLinear } from 'd3'
import { useDimensions } from '@/hooks/useGalleryData'
import { regionError, type CustomRegion, type RegionSettings } from '@/lib/spectrumRegions'
import { TABLEAU } from '@/lib/palettes'
import { Dialog } from './Dialog'
import { PlusIcon, XIcon } from './Icons'
import { ScrubField } from './ScrubField'
import { SpectralRegions, type Region } from './SpectralRegions'
import { BandLibrary } from './SpectrumViewport'

const round = (n: number) => Math.round(n * 10) / 10

/** Everything a viewer can mark on a spectrum: their own named regions, which every FTIR chart shows, and the
 * common bands of this chart. Both are drafts until Apply. A drag on the spectrum supplies the limits of a new
 * region, so drawing one and typing one use the same controls. */
export function SpectrumRegionEditor({ settings, chart, bands, high, low, full, onApply, onClose }: {
  settings: RegionSettings; chart: readonly Region[]; bands: string; high: number; low: number
  full: { high: number; low: number }; onApply: (value: RegionSettings, bands: string) => void; onClose: () => void
}) {
  const preview = useRef<HTMLDivElement>(null)
  const { width } = useDimensions(preview)
  const [builtins, setBuiltins] = useState(settings.builtins)
  const make = (rows: CustomRegion[], selection: boolean): CustomRegion => {
    let n = rows.length + 1
    while (rows.some(r => r.label === 'Region ' + n)) n++
    const colors = [TABLEAU.yellow, TABLEAU.blue, TABLEAU.green, TABLEAU.purple, TABLEAU.orange]
    const span = high - low
    let inset = selection ? 0 : span * 0.45
    while (inset > 0 && rows.some(r => r.hi === round(high - inset) && r.lo === round(high - inset - span / 10))) {
      inset = Math.max(0, inset - span * 0.12)
    }
    return { custom: true, label: 'Region ' + n, hi: round(high - inset), lo: round(selection ? low : high - inset - span / 10),
      visible: true, fill: colors[rows.length % colors.length] }
  }
  const zoomed = high !== full.high || low !== full.low
  const [rows, setRows] = useState(settings.regions)
  const [library, setLibrary] = useState(bands)
  const update = (i: number, patch: Partial<CustomRegion>) => setRows(old => old.map((r, j) => i === j ? { ...r, ...patch } : r))
  const problem = regionError(rows)
  const hasCurrent = rows.some(r => r.hi === round(high) && r.lo === round(low))
  const x = scaleLinear().domain([full.high, full.low]).range([0, width])
  const visible = rows.filter(r => r.visible && r.hi > r.lo)
  const outside = visible.some(r => r.lo >= full.high || r.hi <= full.low)
  return <Dialog label="Spectral regions" className="export-dialog spectrum-editor" onClose={onClose} initialFocus=".region-buttons button">
    <header><strong>Spectral regions</strong><button type="button" aria-label="Close" className="btn quiet" onClick={onClose}><XIcon /></button></header>
    <h3>Your regions</h3>
    <p>Named regions show on every FTIR chart and travel with the link. Zoom to a range first to add exactly that range.</p>
    <div ref={preview} className="region-preview" hidden={!rows.length}>
      <svg width={width} height={30} aria-label="Region preview">
        <SpectralRegions x={x} height={30} regions={[...(builtins ? chart : []), ...visible]} />
      </svg>
      <div><span>{round(full.high)}</span><span>Wavenumber (cm⁻¹)</span><span>{round(full.low)}</span></div>
    </div>
    {rows.map((r, i) => <div className="region-row" key={i}>
      <div className="region-identity">
        <input type="checkbox" aria-label={'Show region ' + (i + 1)} checked={r.visible} onChange={e => update(i, { visible: e.target.checked })} />
        <input type="color" aria-label={'Color for region ' + (i + 1)} value={r.fill} onChange={e => update(i, { fill: e.target.value })} />
        <input className="region-name" aria-label={'Region name ' + (i + 1)} value={r.label} placeholder="Region name" maxLength={40}
          onFocus={e => e.target.select()} onChange={e => update(i, { label: e.target.value })} />
      </div>
      <div className="region-limits">
        <span>High</span><ScrubField label={'High limit ' + (i + 1)} value={r.hi} min={500} max={4000} step={0.1} width={78} onChange={hi => update(i, { hi })} />
        <span>Low</span><ScrubField label={'Low limit ' + (i + 1)} value={r.lo} min={500} max={4000} step={0.1} width={78} onChange={lo => update(i, { lo })} />
      </div>
      <button type="button" aria-label={'Remove region ' + (i + 1)} title="Remove region" className="btn quiet" onClick={() => setRows(rows.filter((_, j) => i !== j))}><XIcon /></button>
    </div>)}
    <div className="region-buttons">
      <button type="button" className="btn" onClick={() => setRows([...rows, make(rows, false)])}><PlusIcon /> Add region</button>
      {zoomed && <button type="button" className="btn" disabled={hasCurrent} onClick={() => setRows([...rows, make(rows, true)])}>Add {round(high)}–{round(low)} cm⁻¹</button>}
    </div>
    {problem && <p role="alert">{problem}</p>}
    {outside && <p>Some regions fall outside this chart’s wavenumbers. They remain available on spectra that cover them.</p>}
    {rows.length > 0 && <label><input type="checkbox" checked={builtins} onChange={e => setBuiltins(e.target.checked)} /> Show the chart’s built-in bands too</label>}
    <h3>Common bands on this chart</h3>
    <p>Highlight shades a band. Exclude hides its trace.</p>
    <BandLibrary value={library} onChange={setLibrary} ranges={[[full.high, full.low]]} />
    <p>Fits, EC predictions and similarity scores stay the same.</p>
    <footer>
      <button type="button" className="btn quiet" onClick={onClose}>Cancel</button>
      <button type="button" className="btn primary" disabled={!!problem} onClick={() => onApply({ builtins, regions: rows }, library)}>Apply regions</button>
    </footer>
  </Dialog>
}
