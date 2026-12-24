import { useMemo, useState } from 'react'
import { useLoaded } from '@/lib/data'
import { baseFilterId } from '@/lib/highlight'
import { selectNativeAnalysis } from '@/lib/nativeScanReview'
import { loadSpartanIndex, loadNativeSite, loadNativeTraces, vibesProvenance } from '@/lib/spartan'
import { SpectrumModal, SpectrumPlot } from '@/components/FilterSpectrumPlot'
import { LinkedSpectra } from '@/components/SpectrumZoom'
import { useAddisStatus, useFilterSpectrum } from '@/lib/filterSpectrum'
import { BASELINE_COLOR, INK } from '@/lib/theme'
import { Combobox } from '@/components/Combobox'
import { DrawerScroll } from '@/components/DrawerShell'
import { TraceChips } from '@/components/TraceChips'
import { solveAirspec, solveVibes } from '@/lib/browserBaselines'

const TRACE_KEYS = ['raw', 'airspec', 'vibes'] as const
type TraceKey = (typeof TRACE_KEYS)[number]
const LABEL: Record<TraceKey, string> = { raw: 'Raw', airspec: 'Spline baseline', vibes: 'VIBES' }
const COLORS = { get raw() { return INK.text }, get airspec() { return BASELINE_COLOR.AIRSpec }, get vibes() { return BASELINE_COLOR['VIBES-full-r70'] } }
const NAMES: Record<TraceKey, string> = { raw: 'Raw absorbance', airspec: 'Corrected, spline baseline', vibes: 'Corrected, VIBES' }
const fmtDate = (d: string) => (d ? new Date(`${d}T00:00:00`).toLocaleDateString(undefined, { day: 'numeric', month: 'short', year: 'numeric' }) : '')

/**
 * The filter's FTIR spectrum from the native SPARTAN archive: raw absorbance, and the AIRSpec and
 * VIBES corrections precomputed for every analysis (no model refit), switched in one control.
 * An analysis the stored runs do not cover (a newer export, a failed stored fit) gets them solved in
 * this browser instead (lib/browserBaselines), labelled as such: AIRSpec at once, VIBES when ticked.
 * Provenance and the HIPS readouts sit behind details so the drawer stays short.
 */
export function NativeFilterMeasurements({ id }: { id: string }) {
  const base = baseFilterId(id)
  const code = /^[A-Z]{4}-\d{4}$/.test(base) ? base.slice(0, 4) : null
  const [choice, setChoice] = useState<{ base: string; analysis: string } | null>(null)
  // any combination of the traces, drawn together; at least one stays on. The spline-corrected
  // spectrum by default (raw where a filter has no AIRSpec trace)
  const [picked, setPicked] = useState<TraceKey[]>(['airspec'])
  const [expanded, setExpanded] = useState(false)
  const state = useLoaded(code, () => loadSpartanIndex().then(async index => {
    const site = index.sites.find(s => s.code === code)
    return { index, data: site ? await loadNativeSite(site) : null }
  }))
  const native = state.data?.data ?? null
  const vibesInfo = state.data?.index.baselines?.vibes ?? null
  // An archive entry is one physical filter (no entry mixes PM2.5, PM10 and blanks), so a PM2.5
  // filter shows its PM2.5 scans; a filter held only as PM10 (ETAD-0248) shows its own PM10 scan,
  // labelled. Blanks are never drawn here.
  const entry = native?.spectra[base]
  const pm25 = entry?.analyses.filter(a => a.filter_type === 'PM2.5') ?? []
  const analyses = pm25.length ? pm25 : entry?.analyses.filter(a => a.filter_type === 'PM10') ?? []
  const pm10 = !pm25.length && analyses.length > 0
  const { analysis, reviewNote } = selectNativeAnalysis(analyses, choice?.base === base ? choice.analysis : undefined)
  const key = `${base}:${analysis?.analysis_id ?? ''}:${entry?.file ?? ''}`
  const current = useLoaded(analysis && entry ? key : null, () => loadNativeTraces(entry!.file, analysis!, vibesInfo?.grid), { deps: [vibesInfo] })
  const error = state.error
  const t = current.data
  // Until the network VIBES run is exported, an Addis filter in the frozen runs shows that run's
  // VIBES trace (10 cm⁻¹ bins), fetched only when VIBES is ticked; elsewhere VIBES is offered only
  // where the export has it (never for a filter without one, e.g. IMPROVE)
  const status = useAddisStatus(code ? id : null)
  const frozenVibes = !!t && !t.vibes && !!status?.in_run
  const frozen = useFilterSpectrum(frozenVibes && picked.includes('vibes') ? id : null, ['VIBES'])
  // no stored trace: solve it here. AIRSpec is a few milliseconds; VIBES waits until it is ticked
  const localAirspec = useMemo(() => (t && !t.airspec ? solveAirspec(t.raw) : null), [t])
  const airspecHere = localAirspec && 'airspec' in localAirspec ? localAirspec : null
  const vibesLocal = !!t && !t.vibes && !frozenVibes
  const solved = useLoaded(vibesLocal && picked.includes('vibes') ? `${key}:vibes` : null, () => solveVibes(t!.raw))
  const vibes = t?.vibes ?? (frozenVibes ? frozen?.series.VIBES : solved.data?.vibes)
  const airspec = t?.airspec ?? airspecHere?.airspec
  const has: Record<TraceKey, boolean> = { raw: !!t, airspec: !!airspec, vibes: !!t?.vibes || frozenVibes || (vibesLocal && !solved.error) }
  const options = TRACE_KEYS.filter(k => has[k])
  const shownKeys = picked.filter(k => has[k])
  const shown = shownKeys.length ? shownKeys : ['raw' as const]
  const series = t ? { raw: t.raw, airspec, vibes } : {}
  const names = { ...NAMES,
    airspec: airspecHere ? 'Corrected, spline baseline (solved in this browser)' : NAMES.airspec,
    vibes: frozenVibes ? 'Corrected, VIBES (saved Addis run, 10 cm⁻¹ bins)' : vibesLocal ? 'Corrected, VIBES (solved in this browser)' : NAMES.vibes }
  const toggle = (k: TraceKey) => setPicked(cur => cur.includes(k) ? (cur.length > 1 ? cur.filter(x => x !== k) : cur) : [...cur.filter(x => has[x]), k])
  const plot = (large = false) => t && <SpectrumPlot spec={{ series }} shown={shown} names={names} colors={COLORS} expanded={large}
    plotLabel={`${shown.map(k => LABEL[k]).join(' and ')} FTIR spectrum`} roundWindow={false}
    actions={!large && <button type="button" className="btn quiet" aria-haspopup="dialog" title="Open a larger plot" onClick={() => setExpanded(true)}>Expand</button>} />
  // the picker is also the legend (components/TraceChips)
  const traces = <TraceChips options={options} shown={shown} labels={LABEL} names={names} colors={COLORS} onToggle={toggle}
    suffix={(k, on) => (k === 'vibes' && on && !vibes ? (vibesLocal ? ' · solving…' : frozenVibes ? ' · loading…' : '') : '')} />
  // which blanks trained this trace's VIBES background, and whether the filter's lot is among them
  const provenance = t?.vibes && analysis ? vibesProvenance(analysis, vibesInfo?.grid) : null
  // what used to sit behind "About this spectrum", now the analysis line's tooltip
  const about = analysis ? [
    `Raw absorbance = −log₁₀(sample/background) at full native resolution (${analysis.n.toLocaleString()} points)${analysis.invalid_points > 0 ? `, ${analysis.invalid_points} nonpositive single-beam pairs shown as gaps` : ''}; filter ${analysis.filter_id}, sample scan ${analysis.sample_scan_id}, background scan ${analysis.background_scan_id}. QC is the source's code; every analysis, repeats included, is kept.`,
    has.airspec ? `Spline baseline (AIRSpec): the APRLssb segmented smoothing spline (df 6 and 4) fitted to this spectrum and subtracted; 1425–4000 cm⁻¹ only, as by design.${airspecHere ? ' Solved in this browser (lib/airspec): the stored baseline runs do not cover this analysis.' : ''}` : '',
    has.vibes && vibesInfo ? `VIBES: a saved blank background (not refitted per filter), applied after averaging this spectrum onto its ${vibesInfo.grid.n.toLocaleString()}-point grid.${provenance ? ` ${provenance.line} ${provenance.detail}` : ''}${vibesLocal ? ' Solved in this browser with the converged WebAssembly solver at the background\'s full rank and tau 0.1: the stored runs do not cover this analysis.' : ''}` : '',
  ].filter(Boolean).join('\n\n') : ''

  if (!code) return null
  return <section className="drawer-section">
    <div className="ftir-head">
      <h3>FTIR spectrum</h3>
      {analysis && <span className="ftir-meta" title={about}>
        {analyses.length > 1
          ? <Combobox label="" title="FTIR analysis" value={String(analysis.analysis_id)} onChange={(v) => setChoice({ base, analysis: v })}
            options={analyses.map(a => ({ key: String(a.analysis_id), label: `Analysis ${a.analysis_id} · ${fmtDate(a.analysis_date)}` }))} />
          : <>Analysis {analysis.analysis_id} · {fmtDate(analysis.analysis_date)}</>}
        {' · '}QC {analysis.qc || '—'}{pm10 && <> · <strong>PM₁₀ filter</strong></>}</span>}
    </div>
    {error ? <p role="alert">The spectrum could not be loaded: {error}</p>
      : !native ? <p className="ftir-meta">{state.data ? 'No native spectrum for this site in this export.' : 'Loading…'}</p>
      : !analysis ? <p className="ftir-meta">{entry
        ? 'The native FTIR archive holds this filter only as a blank scan, so there is no sample spectrum to draw.'
        : 'This filter is not in the native FTIR archive, so there is no spectrum to draw; its measurements come from the public data.'}</p>
      : <LinkedSpectra key={key}>
        {pm10 && <p className="ftir-meta">The archive holds this filter as PM₁₀, not PM₂.₅: its own spectrum is shown, but it sits outside every PM₂.₅ comparison.</p>}
        {reviewNote && <p className="ftir-meta">{reviewNote}</p>}
        {current.error ? <p role="alert">Spectrum could not be loaded: {current.error}</p> : t ? <>{traces}{plot()}</> : <p className="ftir-meta">Loading this filter’s spectrum…</p>}
        {provenance && shown.includes('vibes') && <p className="ftir-meta" title={provenance.detail}>{provenance.line}</p>}
        {t && (airspecHere && shown.includes('airspec') || vibesLocal && shown.includes('vibes') && vibes) && <p className="ftir-meta">
          The stored baseline runs do not cover this analysis, so {[airspecHere && shown.includes('airspec') && 'the spline baseline', vibesLocal && shown.includes('vibes') && vibes && `VIBES (the network background, rank ${solved.data?.rank}, tau 0.1)`].filter(Boolean).join(' and ')} {airspecHere && shown.includes('airspec') && vibesLocal && shown.includes('vibes') && vibes ? 'were' : 'was'} solved in this browser with the same method.</p>}
        {t && !t.airspec && localAirspec && 'error' in localAirspec && <p className="ftir-meta">No spline baseline: {localAirspec.error}.</p>}
        {vibesLocal && solved.error && <p className="ftir-meta" role="alert">VIBES could not be solved here: {solved.error}</p>}
        {expanded && t && <SpectrumModal id={id} title="FTIR spectrum" onClose={() => setExpanded(false)}>
          {traces}{plot(true)}
        </SpectrumModal>}
      </LinkedSpectra>}
  </section>
}

/**
 * The raw HIPS readouts matched to this PM2.5 filter (native archive), as a compact table for the
 * drawer's "Where this filter sits" section, beside the delivered HIPS values. Nothing renders when
 * the filter has none.
 */
export function HipsReadings({ id }: { id: string }) {
  const base = baseFilterId(id)
  const code = /^[A-Z]{4}-\d{4}$/.test(base) ? base.slice(0, 4) : null
  // nothing renders when the filter has none, or the archive cannot be read
  const site = useLoaded(code, () => loadSpartanIndex().then(async index => {
    const s = index.sites.find(x => x.code === code)
    return s ? loadNativeSite(s) : null
  })).data
  const hips = site?.hips[base]?.filter(r => r.filter_type === 'PM2.5') ?? []
  if (!hips.length) return null
  return <DrawerScroll label="HIPS instrument readings"><table className="placement hips-readings">
    <thead>
      <tr><th colSpan={8} title="Instrument transmittance and reflectance readouts from the native archive. They are not the delivered Fabs or BC and never replace them.">HIPS instrument readings</th></tr>
      <tr className="sub"><th>Analysis</th><th>Date</th><th>QC</th><th>nm</th><th>T</th><th>R</th><th>Raw T</th><th>Raw R</th></tr>
    </thead>
    <tbody>{hips.map((r, i) => <tr key={`${r.analysis_id}-${i}`}><td>{r.analysis_id}</td><td>{r.timestamp.slice(0, 10)}</td><td>{r.qc || '—'}</td>
      {[r.Wavelength, r.Transmittance, r.Reflectance, r.TransmittanceRaw, r.ReflectanceRaw].map((v, j) => <td key={j}>{v ?? '—'}</td>)}
    </tr>)}</tbody>
  </table></DrawerScroll>
}
