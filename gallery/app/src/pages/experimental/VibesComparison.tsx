import { useMemo, useState } from 'react'
import { ChartFrame, Empty, Note, Segmented } from '@/components/ChartFrame'
import { createCursor, useCursorValue, type ChartCursor } from '@/components/ChartCursor'
import { Combobox } from '@/components/Combobox'
import { LoadState } from '@/components/ExportState'
import { Key } from '@/components/Key'
import { MultiCombobox } from '@/components/MultiCombobox'
import { PanelPicker } from '@/components/PanelPicker'
import { Panels, type PanelRender } from '@/components/Panels'
import { SpectrumPlot } from '@/components/SpectrumPlot'
import { LinkedSpectra } from '@/components/SpectrumZoom'
import { Eq } from '@/components/Tex'
import { loadBinary, useJsonLoader, useLoaded } from '@/lib/data'
import { downloadCsv } from '@/lib/export'
import { fmt, pct, sci, signed } from '@/lib/format'
import { ExcludedNote, useExclusionSplit, useMarkReason } from '@/lib/markedRows'
import { usePanelPick } from '@/lib/panelPick'
import { nearestIndex, SPECTRUM_RANGE_KEYS, type BandDisplay } from '@/lib/spectra'
import { BASELINE_COLOR, INK, SPECTRAL_REGION } from '@/lib/theme'
import { useSearchParam } from '@/lib/url'
import { fitVibes, loadVibesBackground } from '@/lib/vibes/client'
import { checkComparison, compareScan, decodeScan, DEFAULT_SCANS, formatECChange, QUIET, sampleOptions, sampleStatus, sampleType, SCAN_ORDERS, type ComparisonData, type LibraryScan, type ScanResult } from '@/lib/vibes/comparison'
import { gridWavenumbers } from '@/lib/vibes/resample'
import { sourceOf } from './shared'
import './vibesComparison.css'

const source = sourceOf('VibesComparison')
const FITS = ['fixed', 'newton'] as const
const WINDOWS = ['quiet', 'full'] as const
const REFERENCE_BANDS = [SPECTRAL_REGION.ptfe]
const QUIET_BAND = [{ hi: QUIET[0], lo: QUIET[1], label: 'Quiet' }]
const EMPTY: LibraryScan[] = []
const filterKey = (s: LibraryScan) => s.key
const rebuild = 'uv run aeth gallery rebuild --only vibes-background vibes-comparison'
const study = async (load: ReturnType<typeof useJsonLoader>) => {
  const [data, { meta }] = await Promise.all([load<ComparisonData>('experimental/vibes_comparison.json'), loadVibesBackground()])
  const library = checkComparison(data, meta)
  return { ...data, library, wn: gridWavenumbers(meta.grid), blanks: Object.values(meta.blanks).reduce((a, b) => a + b, 0) }
}
type Study = Awaited<ReturnType<typeof study>>

// Load only the blocks needed for the selected scans. Each index (including a snapshot) owns its entries.
const solved = { fixed: new WeakMap<LibraryScan, Promise<ScanResult>>(), newton: new WeakMap<LibraryScan, Promise<ScanResult>>() }
function solve(data: Study, entry: LibraryScan, mode: typeof FITS[number]) {
  const cache = solved[mode]
  const cached = cache.get(entry)
  if (cached) return cached
  const result = loadBinary(data.blocks[entry.block]).then(async bytes => {
    const s = decodeScan(entry, bytes, data.wn.length)
    if (mode === 'fixed' && s.sigma === null) throw new Error(s.label + ' has no original fit')
    const fit = await fitVibes(Float64Array.from(s.raw), data.rank, data.tau, mode === 'fixed' ? s.sigma! : undefined)
    return compareScan(s, data.wn, data.calibration, fit, mode === 'newton')
  })
  cache.set(entry, result)
  result.catch(() => cache.delete(entry))
  return result
}

export default function VibesComparison() {
  const load = useJsonLoader()
  const { data, error } = useLoaded('vibes-comparison', () => study(load), { deps: [load] })
  const [mode, setMode] = useSearchParam<typeof FITS[number]>('vc.fit', 'fixed', FITS)
  const [selectedRange, setWindow] = useSearchParam<string>('vc.window', 'quiet')
  const window = SPECTRUM_RANGE_KEYS.includes(selectedRange) || selectedRange.startsWith('custom-') ? selectedRange : 'quiet'
  const display = useSearchParam<BandDisplay>('vc.bands', 'shaded', ['gaps', 'shaded'])
  const [order, setOrder] = useSearchParam<typeof SCAN_ORDERS[number]>('vc.order', 'change', SCAN_ORDERS)
  const refit = mode === 'newton'
  const libraryView = refit ? order : 'fixed'
  const library = data?.library ?? EMPTY
  const { counted, marked } = useExclusionSplit(library, filterKey)
  const reason = useMarkReason()
  const byId = useMemo(() => new Map(counted.map(s => [s.id, s])), [counted])
  const options = useMemo(() => sampleOptions(library, libraryView).map(option => {
    if (byId.has(option.key)) return option
    return { ...option, disabled: true, label: option.label + ' · Excluded',
      detail: option.detail + ' · Check Samples settings',
      title: option.title + ' · ' + (reason(option.filterKey) ?? 'Outside the selected filters') }
  }), [library, libraryView, byId, reason])
  const pick = usePanelPick('vc', [...byId.keys()], DEFAULT_SCANS)
  const chosen = pick.ids.flatMap(id => byId.get(id) ?? [])
  const unpaired = chosen.filter(s => !refit && s.sigma === null)
  const available = chosen.filter(s => refit || s.sigma !== null)
  const fits = useLoaded(data && available.length ? mode + ':' + available.map(s => s.analysis).join('|') : null,
    () => Promise.all(available.map(s => solve(data!, s, mode))), { deps: [data] })
  const rows = fits.data
  return <ChartFrame id="vc-comparison" source={source('VibesComparison')}
    title="VIBES side by side — why does one correction change?"
    subtitle="Compare pyvibes 1.0.0 with the browser solver on the same raw scans. Start with the Addis pair or select other samples from the SPARTAN library."
    provenance="gallery/data/export_vibes_comparison.py · network_baselines_20261019 + 20261203 · vibes_newton_refit_20261103 · fixed IMPROVE calibration"
    controls={<>
      <Segmented options={FITS} value={mode} onChange={setMode} optionLabel={v => v === 'fixed' ? '1  Hold σ fixed' : '2  Refit σ with Newton'} />
      <Segmented options={WINDOWS} value={window} onChange={setWindow} optionLabel={v => v === 'quiet' ? 'Quiet window' : 'Full spectrum'} />
      {data && <>
        <MultiCombobox label="Samples" value={pick.ids} options={options} onChange={pick.set} min={1}
          summary="Browse library" searchPlaceholder={refit ? 'Filter ID, site, analysis, early stop, increase…' : 'Filter ID, site, analysis or early stop…'}
          menuClassName={refit ? 'vc-library' : undefined}
          searchNote={refit ? 'EC change (%) · Newton vs original pyvibes · 87 blanks' : undefined}
          title={counted.length.toLocaleString() + ' available scans. Tick samples to compare them, or untick to remove.'} />
        {refit && <Combobox label="Sort" value={order} onChange={setOrder} options={[
          { key: 'change', label: 'Largest EC % change', detail: 'Both increases and decreases, by magnitude' },
          { key: 'presets', label: 'Presets & sites', detail: 'Starting pair, Addis early stops, then the library by site' },
        ]} />}
        <PanelPicker pick={pick} label="" labelOf={id => byId.get(id)?.label ?? id} min={1} adder={false} />
      </>}
      {data && rows && <button className="btn quiet" type="button" onClick={() => save(rows, data.wn)}>Download CSV</button>}
    </>}>
    <LinkedSpectra range={[window, setWindow]} display={display}>
      {unpaired.length > 0 && <Note>The original fit reached its iteration limit for {unpaired.map(s => s.label).join(', ')}.
        Choose “Refit σ with Newton” to inspect {unpaired.length === 1 ? 'this scan' : 'these scans'} without a reference baseline.</Note>}
      {!data ? <LoadState what="the archived spectra and VIBES background" error={error} command={rebuild} />
        : !chosen.length ? <Empty>No selected samples are available. Check filter exclusions or add a sample.</Empty>
        : !available.length ? null
        : !rows ? <LoadState what="the selected VIBES fits" error={fits.error} command={rebuild} />
        : <div className="vc-study">
          <div className="vc-intro" aria-live="polite">
            <div>{refit ? <><strong>Newton refits the noise scale (σ) using the same objective.</strong> A smaller σ lets the baseline move farther from the mean blank. Compare the change in the objective (ELBO) within each scan.</>
              : <><strong>Both solvers use the noise scale (σ) saved by pyvibes.</strong> Overlapping curves show how closely the baseline solvers agree. Choose “Refit σ with Newton” to rank samples by EC change.</>}</div>
            <span>{data.blanks} blanks · rank {data.rank} · τ = {data.tau}</span>
          </div>
          <ComparisonPlots key={mode + fits.key} rows={rows} wn={data.wn} full={window === 'full'} />
          {rows.some(r => r.scan.lotSpecific) && <Note>For lot 241/241a, other gallery charts use a lot-specific background. Here both solvers use the same 87 blanks.</Note>}
          <details className="vc-method">
            <summary>Why can the same equations give different corrections?</summary>
            {refit && <p><strong>Sample ranking.</strong> The dropdown shows 100 × (Newton EC − original EC) / original EC.
              We rank increases and decreases by size before rounding. A dash means the original EC is zero or negative, the scan has no matching fit, or it is outside the PM2.5 comparison.</p>}
            <p><strong>Noise estimation.</strong> The original L-BFGS-B solver reports convergence when consecutive objective values change very little. The study flagged successful fits that stopped in fewer than 30 iterations for review.
              An improvement may still be possible in another direction. Newton uses the curvature of the same evidence lower bound (ELBO) to choose its steps.
              Compare the objective values within each sample. A higher ELBO is a better fit to this objective.</p>
            <p><strong>Baseline estimation.</strong> Given the raw spectrum y and blank model μ + Wx, both solvers minimize the same penalized pinball loss.</p>
            <Eq label="Pinball loss plus the noise scale times the squared coefficient norm divided by two">{'\\sum_j \\rho_\\tau(y_j-\\mu_j-(Wx)_j) + \\frac{\\sigma}{2}\\lVert x\\rVert^2'}</Eq>
            <p>For fixed σ greater than zero, the penalty makes the minimum unique. A smaller σ lets the baseline move farther from the mean blank.
              The gap check bounds error in the baseline objective at that σ. It cannot tell us whether σ is correct.</p>
            <p>Each comparison uses the same {data.blanks}-blank background, including for lots with separate backgrounds in the production gallery. We use the archived {data.wn.length.toLocaleString()} input channels and the saved CLARABEL baseline at its original 32-bit precision.
              The browser solves the baseline in double precision. The quiet-window statistic is the mean absolute corrected absorbance from 2,500 to 2,000 cm⁻¹.
              One mAU is 0.001 absorbance units (AU). The maximum baseline difference always covers the full spectrum.</p>
          </details>
          <Note>Both corrections use the same {data.calibration.components}-component IMPROVE calibration to predict elemental carbon (EC). The comparison measures how the prediction changes. It cannot establish EC accuracy without an independent reference. We omit EC for field blanks and PM10 scans.</Note>
        </div>}
      <ExcludedNote count={new Set(marked.map(filterKey)).size} />
    </LinkedSpectra>
  </ChartFrame>
}

function ComparisonPlots({ rows, wn, full }: { rows: ScanResult[]; wn: number[]; full: boolean }) {
  const [cursor] = useState(createCursor)
  const original = BASELINE_COLOR['VIBES-full-r70'], live = INK.good
  const label = rows[0].fit.fitted ? 'Newton refit' : 'Browser at saved σ'
  const traces = (hasOriginal: boolean) => [
    ...(hasOriginal ? [{ label: 'Original pyvibes', color: original, kind: 'dash' as const }] : []),
    { label, color: live, kind: 'line' as const },
  ]
  return <>
    <Key items={traces(rows.some(row => row.saved))}>
      <span data-export="skip">Drag on any spectrum to zoom all panels. Use ← → to step through matching channels.</span>
    </Key>
    <Panels label="VIBES corrections by sample" wrap maxCols={2} minHeight={175} share="y" mode="Shared" gap={18} letters={false}
      panels={rows.map(row => ({
        key: row.scan.id, title: row.scan.key, min: 315,
        note: sampleStatus(row.scan) + ' · ' + sampleType(row.scan) + ' · analysis ' + row.scan.analysis,
        render: ({ width, height, expanded }: PanelRender) => <>
          {expanded && <Key items={traces(!!row.saved)} />}
          <SpectrumPlot width={width} height={height === null ? 218 : Math.max(175, height - 210)}
            includeZero zeroLine hover="readout" cursor={cursor}
            regions={full ? REFERENCE_BANDS : undefined} annotations={full ? QUIET_BAND : undefined}
            yLabel="Corrected absorbance (mAU)" readoutFormat={v => fmt(v, 3) + ' mAU'}
            series={[
              { id: 'browser', label, wn, y: row.live.signal, color: live, width: 2.6 },
              ...(row.saved ? [{ id: 'reference', label: 'Original pyvibes', wn, y: row.saved.signal, color: original, width: 1.8, dash: '6 4' }] : []),
            ]} />
          <Readout row={row} wn={wn} cursor={cursor} />
          <Metrics row={row} />
        </>,
      }))} />
  </>
}

/** Read the same channel below every panel, even when the pointer is in a different one. */
function Readout({ row, wn, cursor }: { row: ScanResult; wn: number[]; cursor: ChartCursor }) {
  const at = useCursorValue(cursor)
  const i = at === null ? -1 : nearestIndex(wn, at)
  return <div className="vc-readout" data-export="skip" aria-live="polite">
    {i < 0 ? row.maxDiff === null ? <>No original baseline available</> : <>Max baseline difference <b>{row.maxDiff < 0.0001 ? sci(row.maxDiff, 2) : fmt(row.maxDiff, 5)} AU</b></>
      : <><b>{fmt(wn[i], 1)} cm⁻¹</b><span>{row.saved && <>Original {fmt(row.saved.signal[i])} · </>}Browser {fmt(row.live.signal[i])} mAU</span></>}
  </div>
}

function Metrics({ row }: { row: ScanResult }) {
  const { scan, fit, live, saved } = row
  const pm = scan.type === 'PM2.5'
  return <div className="vc-metrics">
    <table aria-label={scan.label + ' fit comparison'}>
      <thead><tr><th>Measure</th><th>pyvibes</th><th>{fit.fitted ? 'Newton' : 'Fixed σ'}</th></tr></thead>
      <tbody>
        <tr><th scope="row">Noise scale σ</th><td>{fmt(scan.sigma, 7)}</td><td>{fmt(fit.sigma, 7)}</td></tr>
        {fit.fitted && <tr><th scope="row">Objective (ELBO)</th><td>{fmt(scan.elbo, 2)}</td><td>{fmt(fit.elbo, 2)}</td></tr>}
        <tr><th scope="row">Quiet window (mAU)</th><td>{fmt(saved?.quiet)}</td><td>{fmt(live.quiet)}</td></tr>
        {pm && <tr><th scope="row">EC (µg/filter)</th><td>{fmt(saved?.ec, 4)}</td><td>{fmt(live.ec, 4)}</td></tr>}
      </tbody>
    </table>
    <div>
      <p><Interpretation row={row} /></p>
      <small>{scan.city} · {scan.date && scan.date + ' · '}QC {scan.qc} · Original fit · {scan.iterations.toLocaleString()} iterations
        &nbsp; · &nbsp; Browser baseline certified (gap {sci(fit.gap)})</small>
    </div>
  </div>
}

function Interpretation({ row }: { row: ScanResult }) {
  const { scan, fit, live, saved } = row
  if (!saved || scan.sigma === null || scan.elbo === null) return <>The original fit reached its iteration limit. Only the Newton correction is available.</>
  if (!fit.fitted) return <>Both solvers use the same σ. The original quiet-window mean absolute absorbance is {fmt(saved.quiet)} mAU.</>
  const ratio = fit.sigma / scan.sigma
  const shift = live.ec - saved.ec
  return <>
    <strong>{ratio < 0.5 ? <>σ falls by a factor of {fmt(1 / ratio, 1)}.</>
      : <>σ changes by {pct(Math.abs(ratio - 1), 3)}.</>}</strong>{' '}
    ELBO change {signed(fit.elbo - scan.elbo, 3)}.{' '}
    {scan.type === 'PM2.5' && <>
      {Math.abs(shift) < 0.0001 ? <>Predicted EC changes by less than 0.0001 µg/filter</>
        : <>Predicted EC {shift < 0 ? 'falls' : 'rises'} by {fmt(Math.abs(shift), Math.abs(shift) < 0.01 ? 4 : 2)} µg/filter</>}
      {scan.ecChange !== null && <> (<strong>{formatECChange(scan.ecChange)}</strong>)</>}.
    </>}
  </>
}

function save(rows: ScanResult[], wn: number[]) {
  downloadCsv(['filter_id', 'analysis_id', 'mode', 'wavenumber_cm-1', 'raw_AU', 'reference_baseline_AU', 'browser_baseline_AU',
    'reference_corrected_AU', 'browser_corrected_AU', 'reference_sigma', 'browser_sigma', 'reference_ec_ug_filter', 'browser_ec_ug_filter'],
  rows.flatMap(({ scan, fit, live, saved }) => wn.map((w, j) => [scan.filter, scan.analysis, fit.fitted ? 'newton' : 'fixed', w,
    scan.raw[j], scan.baseline?.[j] ?? null, fit.baseline[j], saved ? saved.signal[j] / 1000 : null, live.signal[j] / 1000,
    scan.sigma, fit.sigma, scan.type === 'PM2.5' ? saved?.ec ?? null : null, scan.type === 'PM2.5' ? live.ec : null])),
  'VIBES comparison ' + (rows[0].fit.fitted ? 'Newton' : 'fixed sigma'))
}
