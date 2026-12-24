import { useMemo, useRef } from 'react'
import { ChartFrame, Empty, Segmented, Select, Toggle } from '@/components/ChartFrame'
import { LoadState } from '@/components/ExportState'
import { Combobox } from '@/components/Combobox'
import { ChartGuide } from '@/components/ChartGuide'
import { ReviewLimit } from './ReviewLimit'
import { Panels } from '@/components/Panels'
import { FacetGrid } from '@/components/FacetGrid'
import { BarRows } from '@/components/BarRows'
import { usePmfDisplay, useSpectrumLegend } from '@/components/PmfSpectrumTools'
import { useSpectralSelection } from '@/components/SpectrumViewport'
import { PmfSpectrumPlot as SpectrumPlot } from '@/components/SpectrumPlot'
import { useFitHeight } from '@/lib/chartFit'
import { useSearchParam } from '@/lib/url'
import { useHighlightActions, baseFilterId } from '@/lib/highlight'
import { useFixedPmf, useProjectedRows } from '@/lib/fixedPmfSession'
import { massFields, patterns, profileArea, residualField, shareFields, totalField, within, type IdentifiedRun, type Projection } from '@/lib/fixedPmf'
import { ProfileLibrary } from './ProfileLibrary'
import { spectrumLines } from '@/lib/spectra'
import { fmt, pct } from '@/lib/format'
import { INK } from '@/lib/theme'
import { PAPER_COLORS } from '@/lib/pmfPaper'
import type { FilterRow, MetaFile } from '@/lib/types'

const views = ['Profiles', 'Reconstruction', 'Weights'] as const
const scales = ['Peak = 1', 'Area = 1', 'In this sample', '‰ of profile'] as const
const layouts = ['Overlay', 'Separate'] as const
const units = ['Share', 'µg/m³'] as const
const measures = [totalField, residualField, ...shareFields, ...massFields]

export function FilePick({ advanced }: { advanced?: boolean }) {
  const { run, load, close, bundles, choose, index } = useFixedPmf()
  const ref = useRef<HTMLInputElement>(null)
  return <>
    {bundles.length > 1 && <Select label="Active bundle" options={bundles} value={bundles[index]}
      onChange={v => choose(bundles.indexOf(v))} />}
    <input ref={ref} type="file" accept=".pmf" hidden aria-label="Private PMF bundle" onChange={e => {
      const file = e.target.files?.[0]
      if (file) load(file, advanced && !!run)
      e.target.value = ''
    }} />
    <button className="btn" onClick={() => ref.current?.click()}>{run ? advanced ? 'Add bundle' : 'Replace file' : 'Open PMF file'}</button>
    {!!bundles.length && <button className="btn quiet" onClick={close}>{bundles.length > 1 ? 'Unload all' : 'Unload'}</button>}
  </>
}

function traces(run: IdentifiedRun, sample: Projection, mode: number, scale: string, colors: string[]) {
  const { start, n, x, fits } = sample
  const wn = Array.from(run.grid.subarray(start, start + n))
  const terms = fits.map(f => run.profiles.map((h, j) => Array.from(h.subarray(start, start + n), v => v * f.coef[j])))
  const modeled = terms.map(t => wn.map((_, j) => t.reduce((a, h) => a + h[j], 0)))
  const massScale = scale === 'In this sample'
  const profiles = spectrumLines(massScale ? wn : Array.from(run.grid), patterns.map((label, i) => {
    const h = run.profiles[i]
    const div = scale === 'Peak = 1' ? Math.max(...h) : scale === 'Area = 1' ? profileArea(run.grid, h) : h.reduce((a, b) => a + b, 0) / 1000
    return { label, color: colors[i], y: massScale ? terms[mode][i] : Array.from(h, v => div > 0 ? v / div : NaN) }
  }))
  const names = ['Reference', run.alternative]
  const palette = [INK.accent, INK.warn]
  const comparison = (ys: number[][]) => spectrumLines(wn, ys.map((y, i) => ({ label: names[i], color: palette[i], y })))
  return { profiles,
    scan: spectrumLines(wn, [{ label: 'Measured', color: INK.fit, y: Array.from(x) },
      { label: 'Reconstruction', color: palette[mode], y: modeled[mode], dash: '5 3' }]),
    errors: comparison(run.errors.map(a => Array.from(a.subarray(start, start + n)))),
    residuals: comparison(modeled.map(f => f.map((v, j) => x[j] - v))),
  }
}

function Spectrum({ run, sample, colors, view, layout, scale, focus, height, width }: {
  run: IdentifiedRun; sample: Projection; colors: string[]; view: string; layout: string; scale: string
  focus: string; height: number; width: number
}) {
  const { mode } = useFixedPmf()
  const t = useMemo(() => traces(run, sample, mode, scale, colors), [run, sample, mode, scale, colors])
  const common = { hover: 'readout' as const, includeZero: true, readoutFormat: (v: number) => fmt(v, 6) }
  const label = scale === 'In this sample' ? 'Absorbance' : scale === 'Peak = 1' ? 'Relative to peak' : scale === 'Area = 1' ? 'Area-normalized intensity' : '‰ per channel'
  const shapes = t.profiles.filter(r => focus === 'All' || r.id === focus)
  const keys = view === 'Profiles' ? shapes : view === 'Weights' ? t.errors : t.scan
  const { legend, visible, dim } = useSpectrumLegend('fixed.' + view, keys)
  const drawn = keys.filter(visible)
  const compare = view === 'Weights'
  const half = Math.max(155, Math.floor(height / 2))
  return <>
    {!drawn.length ? <Empty>Choose a trace below to show it.</Empty> : view === 'Profiles' ? layout === 'Separate'
      ? <FacetGrid items={drawn} title={f => f.id} minCell={260} maxCols={2} render={(f, w, _, cell) => <>
          <SpectrumPlot {...common} width={w} series={[f]} height={cell.expanded ? 380 : 180} yLabel={label} /></>} />
      : <SpectrumPlot {...common} series={drawn} dim={dim} width={width} height={height} yLabel={label} />
    : <>
      <SpectrumPlot {...common} width={width} height={half} series={drawn} dim={dim}
        yLabel={compare ? 'Blank SE' : 'Absorbance'} yFormat={compare ? v => v ? v.toExponential(1) : '0' : undefined} />
      <SpectrumPlot {...common} width={width} height={half} series={compare ? t.residuals.filter(visible) : [t.residuals[mode]]} zeroLine yLabel="Residual" />
    </>}
    {legend}
  </>
}

interface Props {
  rows: FilterRow[]
  meta: MetaFile
  sites?: MetaFile['sites']
  loading?: boolean
  advanced?: boolean
  onSites?: (codes: string[]) => void
  onChart?: (tab: 'evolution' | 'correlation', field: string) => void
}

export function FixedProfiles({ rows, meta, sites = meta.sites, loading, advanced, onSites, onChart }: Props) {
  const session = useFixedPmf()
  const { run, codes, mode, limit, modes, weight, setWeight, setRule, setCustom } = session
  const height = useFitHeight()
  const { setRaw, setShade } = useSpectralSelection('fixedprofiles')
  const [mixture, setMixture] = useSearchParam<'on' | 'off'>('fixed.mixture', 'on', ['on', 'off'])
  const { setWindow, setHeight } = usePmfDisplay('fixedprofiles', false)
  const [, resetExpandedHeight] = useSearchParam<string>('fixedprofiles.expandedHeight', '')
  const [, resetProfiles] = useSearchParam<string>('fixed.Profiles.hidden', '')
  const [, resetWeights] = useSearchParam<string>('fixed.Weights.hidden', '')
  const [, resetScan] = useSearchParam<string>('fixed.Reconstruction.hidden', '')
  const reset = () => {
    setRaw(''); setShade('on'); setMixture('on'); setHeight(''); resetExpandedHeight(''); resetProfiles(''); resetWeights(''); resetScan('')
    setView('Profiles'); setScale('Peak = 1'); setLayout('Overlay'); setWindow('Full spectrum')
    setWeight('Reference'); setRule('Reference'); setCustom('10'); setFocus('All'); setUnit('Share'); setField(totalField)
  }
  const { pinnedId, setPinned, openSample } = useHighlightActions()
  const [view, setView] = useSearchParam<typeof views[number]>('fixed.view', 'Profiles', views)
  const [scale, setScale] = useSearchParam<typeof scales[number]>('fixed.scale', 'Peak = 1', scales)
  const [layout, setLayout] = useSearchParam<typeof layouts[number]>('fixed.layout', 'Overlay', layouts)
  const [unit, setUnit] = useSearchParam<typeof units[number]>('fixed.unit', 'Share', units)
  const [focus, setFocus] = useSearchParam<string>('fixed.focus', 'All', ['All', ...patterns])
  const [field, setField] = useSearchParam<string>('fixed.plot', totalField, measures)
  const colors = useMemo(() => patterns.map(label => meta.pmf_sources?.find(s => s.name === label)?.color ?? PAPER_COLORS[label]), [meta.pmf_sources])
  const filtered = useProjectedRows(rows)
  const options = useMemo(() => filtered.map(({ row, sample }) => ({
    key: row.id, label: sample.id, detail: row.date, group: row.site,
  })), [filtered])
  const idx = filtered.findIndex(({ row }) => row.id === baseFilterId(pinnedId ?? ''))
  const current = filtered[Math.max(0, idx)]
  const sample = current?.sample
  const fit = sample?.fits[mode]
  const count = filtered.filter(r => within(r.sample.fits[mode], limit)).length
  const picked = meta.sites.map(s => s.code)
  const names = new Map(sites.map(x => [x.code, x.name]))
  const allPicked = codes.length === picked.length && codes.every(code => picked.includes(code))
  const site = picked.length === 1 && codes.includes(picked[0]) ? picked[0] : allPicked ? '*' : ''
  const step = (by: number) => setPinned(filtered[(Math.max(0, idx) + by + filtered.length) % filtered.length].row.id)
  const share = unit === 'Share'
  const format = (x: number) => share ? pct(x, 1) : fmt(x, 3)
  const bars = sample ? patterns.map((label, i) => {
    const values = sample.fits.map(f => !share ? f.mass[i] : f.total ? f.mass[i] / f.total : null)
    const other = values[1 - mode]
    return { key: label, label, value: values[mode], color: colors[i],
      marks: other == null ? [] : [{ value: other, color: INK.fit }],
      tip: [label, ...values.map((v, j) => (j ? run!.alternative : modes[j]) + ' · ' + (v === null ? 'undefined' : format(v)))] }
  }) : []
  return <ChartFrame id="fixedprofiles" title="Fixed PMF profiles"
    subtitle="Fit five nonnegative amplitudes to each prepared spectrum. Only the blank weighting changes the fit. Window, mask and scale change the drawing. The limit changes the review flag."
    provenance="Five recovered Addis profiles, projected locally using blank standard errors. Shares are of modelled organic matter. Outside Addis they describe resemblance to the reference patterns."
    controls={<>
      {advanced && run && <button className="btn" onClick={() =>
        document.querySelector('[data-chart-key="sitepmf"]')?.scrollIntoView({ block: 'center' })}>Compare site profiles</button>}
      {advanced && <ProfileLibrary onSites={onSites} />}
      {!run && <FilePick advanced={advanced} />}
      {run && <>
        {onSites && <Select label="PMF site" value={site} options={site ? ['*', ...codes] : ['', '*', ...codes]}
          optionLabel={s => s === '*' ? 'All sites in file' : !s ? 'Samples selection' : names.has(s) ? s + ' · ' + names.get(s) : s}
          onChange={v => { if (v) onSites(v === '*' ? codes : [v]) }} />}
        {!!options.length && <>
          <Combobox label="Filter" search value={current.row.id} options={options} onChange={setPinned} />
          <button className="btn" aria-label="Previous PMF filter" onClick={() => step(-1)}>‹</button>
          <button className="btn" aria-label="Next PMF filter" onClick={() => step(1)}>›</button>
          <button className="btn" onClick={() => openSample(current.row.id)}>Open record</button>
        </>}
        <Segmented label="View" value={view} options={views} onChange={setView} />
        {view === 'Profiles' && <>
          <Segmented label="Scale" value={scale} options={scales} onChange={setScale}
            optionLabel={s => s === 'Area = 1' ? 'Normalized area' : advanced && s === 'In this sample' ? 'Fitted amplitude' : s} />
          <Segmented label="Layout" value={layout} options={layouts} onChange={setLayout} />
          <Select label="Pattern" value={focus} options={['All', ...patterns]} onChange={v => { setFocus(v); resetProfiles('') }} />
        </>}
        <Toggle label="Fitted mixture" checked={mixture === 'on'} onChange={on => setMixture(on ? 'on' : 'off')} />
        {mixture === 'on' && <Segmented label="Organic matter" value={unit} options={units} onChange={setUnit} />}
        {advanced && <button className="btn" onClick={reset}>Reset settings</button>}
        <Segmented label="Blank weights" value={weight} options={modes} onChange={setWeight}
          optionLabel={v => v === 'Alternative' ? run.alternative : v} />
        <ReviewLimit />
        <FilePick advanced={advanced} />
      </>}
    </>}>
    {session.error || session.loading || loading ? <LoadState what="PMF and gallery samples" error={session.error} />
    : !run ? <Empty>Open a private .pmf bundle to score prepared filters in this browser. The file stays on this device.</Empty>
    : !sample || !fit ? <Empty>No eligible spectra match the current Samples selection. Choose a PMF site or widen the date and season filters.</Empty>
    : <>
      {advanced && <div className="connected-readout">
        <strong>Addis · {run.version.slice(0, 10) || 'Five profiles'}</strong>
        <span>Changes fit · {mode ? run.alternative : 'Reference'} weights</span>
        <span>Flags only · residual ≤ {pct(limit, 2)}</span>
        <span>Display only · scale, layout, units and window</span>
      </div>}
      <p className="chart-note"><strong>{sample.id}</strong> · {current.row.site} · {current.row.date}
        {current.row.date !== sample.date && <> · Scan date {sample.date} differs from the gallery date. Matched by filter ID.</>}
        {' · '}{sample.ref ? 'Addis reference' : current.row.code === 'ETAD' ? 'Additional Addis filter' : 'Addis patterns only. Local sources unverified.'}
        {' · '}Residual {pct(fit.residual, 2)} · <strong>{within(fit, limit) ? 'Within limit' : 'Review fit'}</strong> ({pct(limit, 2)})
        {' · '}{count} of {filtered.length} eligible filters within limit
        {idx < 0 && pinnedId && <> · The pinned filter is outside this selection. Showing the first match.</>}
      </p>
      <Panels letters={false} show={mixture === 'on' ? undefined : ['spectra']} panels={[
        { key: 'spectra', title: view, min: 335, basis: 640, render: p => <>
          <Spectrum run={run} sample={sample} colors={colors} view={view} layout={layout} scale={scale}
            focus={focus} width={p.width} height={p.expanded ? Math.max(275, Math.min(580, globalThis.innerHeight - 260)) : Math.max(185, (p.height ?? height ?? 380) - 46)} /> </> },
        { key: 'mixture', title: 'Fitted mixture', note: fmt(fit.total, 3) + ' µg/m³', min: 280, basis: 360, max: 460, render: p =>
          share && !fit.total ? <Empty>Zero fitted mass. Shares are undefined.</Empty> : <>
            <BarRows width={p.width} rows={bars} rowHeight={32} barHeight={16} format={format} selected={view === 'Profiles' ? focus : null}
              domain={[0, share ? 1 : Math.max(.001, ...sample.fits.flatMap(f => f.mass)) * 1.02]}
              axis={{ label: share ? 'Share of modelled OM' : 'Modelled OM (µg/m³)', ticks: 4 }}
              onRow={r => { resetProfiles(''); setFocus(focus === r.key ? 'All' : r.key); setView('Profiles') }} />
            {view === 'Weights' && <p className="chart-note">Residuals · Reference {pct(sample.fits[0].residual, 2)} · Alternative {pct(sample.fits[1].residual, 2)}</p>}
          </> },
      ]} />
      {onChart && <div className="frame-controls">
        <Select label="Plot" value={field} options={measures} onChange={setField} />
        <button className="btn" onClick={() => { setPinned(current.row.id); onChart('evolution', field) }}>Time series</button>
        <button className="btn" onClick={() => { setPinned(current.row.id); onChart('correlation', field) }}>Compare with HIPS BC</button>
      </div>}
      <ChartGuide trigger="How the settings work" heading="Fitting and reviewing a filter">
        <p>Blank weights change the estimated mixture, fitted amplitudes and residual. Peak and area views keep the same shapes. The short marks in the bars show the other weighting.</p>
        <p>Each pattern keeps its shape. Fitted amplitude scales it to this sample. Normalized area integrates each shape over its two fitted windows before zooming. Residuals are measured minus fitted absorbance. The model excludes the CO₂ gap. The plotted window and spectral masks affect display only.</p>
        <p>A review limit is the 95th percentile of the reference filters’ residuals under the named weighting. Leave it fixed to compare fits at one cutoff. The original blank set is unconfirmed. “Follow weights” follows the chosen weighting. A custom limit changes only the flag. Other charts can use the Fixed PMF fields, including the flag (1 within limit, 0 above). The archived 2023 series stays separate.</p>
        {run.weights.map((w, i) => <p key={i}>{i ? run.alternative : modes[i]} · {pct(w.limit, 2)} limit · {w.blanks.join(', ')}</p>)}
      </ChartGuide>
    </>}
  </ChartFrame>
}
