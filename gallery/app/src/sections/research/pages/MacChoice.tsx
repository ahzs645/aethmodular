import { useCallback, useMemo } from 'react'
import * as d3 from 'd3'
import { ChartFrame, Empty, Note, Segmented } from '@/components/ChartFrame'
import { Crossplot, type CrossLine, type CrossPoint } from '@/components/Crossplot'
import { FormulaGraph } from '@/components/FormulaGraph'
import { FacetGrid } from '@/components/FacetGrid'
import { Figure } from '@/components/Figure'
import { Key } from '@/components/Key'
import { Legend, useLegend } from '@/components/Legend'
import { SweepPlot, histogramSeries } from '@/components/SweepPlot'
import { useChartOptions } from '@/lib/chartOptions'
import { useColourScheme } from '@/lib/colourSchemes'
import { useExport } from '@/lib/data'
import { f2, fmt, signed } from '@/lib/format'
import { slopeAt, useMac } from '@/lib/mac'
import { centredSums, macGraph } from '@/lib/macEquations'
import { ExcludedNote, FixedSetNote, useCountedFilter, useSampleSplit } from '@/lib/markedRows'
import { SidebarControls } from '@/lib/pageSidebar'
import { categoricalScale } from '@/lib/palettes'
import { FIT_STYLE, useRegressions } from '@/lib/regressionPrefs'
import type { Estimator } from '@/lib/regressionMethods'
import { quantile, regression } from '@/lib/stats'
import { num, type Row } from '@/lib/table'
import { INK } from '@/lib/theme'
import type { CalibRun, CalibRunsFile, FilterRow } from '@/lib/types'
import { baseId } from '../common/pythonPmf'
import { useSearchParam } from '@/lib/url'
import type { SectionPageProps } from '../../types'
import { evalDates, explorerFit, lineOf, type ExplorerFit } from '../common/explorerFit'
import { ADDIS, BASIS_NOTE, num as rowNum, useConcRows } from '../common/ui'
import { PageIntro, presetName, provenance, rows, useCalibRuns, useRunPlace, useSpectral, Waiting } from './spectralCommon'

const MAC10 = '#2b6cb0', MAC6 = '#c05621'
const siteName = (runs: CalibRunsFile, t: string) => runs.targets[t]?.label.split(':')[0] ?? t
/** the explorer's calibration targets by SPARTAN site code, so the Filters panel's site pick chooses them */
const TARGET_OF: Record<string, string> = { ETAD: 'addis', CHTS: 'chts', ETBI: 'etbi', INDH: 'indh', USPA: 'uspa' }
/** what a chart of the explorer's filters says when Samples leaves it none */
const NO_EVAL = 'No explorer evaluation filter is in these Samples: pick Addis, Beijing, Bishoftu, Delhi or Pasadena in the Samples panel, or widen the dates and seasons.'
const NO_ADDIS = 'No Addis filter of ftir_19 is in these Samples: pick Addis Ababa (ETAD) in the Samples panel, or widen its dates and seasons.'
/** the explorer saved Deming and OLS fits only: the Regression fits setting draws those of its choices */
const SAVED_FITS: readonly Estimator[] = ['deming', 'ols']
type EvalSet = 'fixed' | 'all'

/** the page's choices from the Filters panel: its calibration sites (Addis when none is picked, which then has no filters in view), its filters, its fits */
interface MacView { targets: string[]; set: EvalSet; fits: Estimator[]; unsaved: Estimator[]
  /** does Samples leave a filter of this target and date in view */
  inView: (target: string, date: string | null | undefined) => boolean }

/**
 * ftir_16 and ftir_19: MAC 6 or 10. HIPS enters every crossplot as x = Fabs/MAC, so the MAC rescales
 * x: each calibration keeps its intercept and R² and its slope scales by MAC/10 (lib/mac). The explorer
 * saved every preset's fits at MAC 6, 10 and 17 (calibration_runs.json), which obey that exactly, so the
 * page draws any MAC: the one set under Plot → units by default. ftir_19's six setups are refitted here from
 * its per-filter table; ftir_16's IMPROVE bridge says which MAC the network supports. The explorer's and ftir_19's
 * filters follow Samples by their eval dates, and the implied MAC is computed from the rows in view at any site (the
 * Adama OC/EC stays Ethiopia's). The bridge, Adama scenarios, ChemSpec check and power table stay saved: the ChemSpec
 * table is ftir_16's 175 filters, and the rows at this page's preset hold 232 with both values, so they cannot redraw it.
 */
export function MacChoice({ picked, rows: viewRows, meta }: SectionPageProps) {
  const concRows = useConcRows(viewRows, meta)
  const { data, error } = useSpectral('mac_choice')
  const { runs, error: runsError } = useCalibRuns()
  const [set, setSet] = useSearchParam<EvalSet>('mac.set', 'fixed', ['fixed', 'all'])
  const { methods } = useRegressions()
  const inView = useRunPlace(runs, viewRows, meta)

  if (!data || !runs) return <Waiting error={error || runsError} />
  const summary = rows(data, 'bridge_summary')
  const picks = Object.keys(runs.targets).filter((t) => [...picked].some((c) => TARGET_OF[c] === t))
  const view: MacView = { targets: picks.length ? picks : ['addis'], inView, set,
    fits: methods.filter((m) => SAVED_FITS.includes(m)), unsaved: methods.filter((m) => !SAVED_FITS.includes(m)) }
  return <>
    <SidebarControls title="MAC page">
      <Segmented label="Evaluation filters" value={set} options={['fixed', 'all'] as const} onChange={setSet}
        optionLabel={(o) => (o === 'fixed' ? 'Fixed cohort' : 'All pairs')} />
    </SidebarControls>
    <PageIntro id="mac-intro" title="MAC 6 or 10 — the choice moves every slope and no intercept" data={data}
      notebooks="research/ftir_ec_phase3/ftir_16_mac_decision_prep, ftir_19_mac_effect_on_calibrations; ftir_31 §1.11 (the pivot with Deming)">
      <p>The 28 Oct meeting page §4 has the MAC by season. This page applies MAC 6 and 10 to every calibration the explorer exported, and sets them against the IMPROVE evidence.</p>
      <FixedSetNote subject="each of the IMPROVE bridge, Adama-scenario, ChemSpec and power figures" what="ftir_16's saved tables (every other chart on this page follows it)" />
    </PageIntro>

    <MacOneToOne runs={runs} view={view} />
    <MacEquations />

    <MacPivot runs={runs} view={view} />

    <SetupsAtMac rows={rows(data, 'setup_filters')} saved={rows(data, 'setups')} runs={runs} provenance={provenance(data, ['setup_filters', 'setups'])} />

    <ChartFrame id="mac-bridge" title="The IMPROVE bridge — at Addis-like composition the implied MAC is centred on 10"
      subtitle={`Implied MAC = HIPS Fabs ÷ TOR EC on matched IMPROVE filters, by decile of TOR OC/EC: median and IQR. ${summary.map((r) => `${r.population}: median ${f2(r.median)} (IQR ${f2(r.p25)}–${f2(r.p75)}, n = ${Number(r.n).toLocaleString()})`).join('; ')}. The upper tail at high OC/EC fits Fabs carrying non-EC absorption that scales with organics. IMPROVE and SPARTAN HIPS comparability is assumed.`}
      provenance={provenance(data, ['bridge', 'bridge_summary'], 'ftir_16 §5 and ftir_31 §3.')}>
      <SweepPlot series={[{ id: 'bridge', label: 'implied MAC', color: MAC10, interval: 'whisker',
        points: rows(data, 'bridge').map((r) => ({ x: String(r['OC/EC decile']), y: num(r.MAC_median), lo: num(r.MAC_p25), hi: num(r.MAC_p75),
          tip: [`OC/EC decile ${r['OC/EC decile']}`, `median ${f2(r.MAC_median)} (IQR ${f2(r.MAC_p25)}–${f2(r.MAC_p75)})`, `n = ${Number(r.n).toLocaleString()}`] })) }]}
        xScale="point" xLabel="TOR OC/EC decile (range)" yLabel="Implied MAC (m²/g)" include={[0]}
        yMarkers={[{ at: 6, label: 'MAC 6', color: MAC6 }, { at: 10, label: 'MAC 10', color: MAC10 }]} height={300} />
    </ChartFrame>

    <Figure kind="intervals" id="mac-adama" data={rows(data, 'adama_scenarios')} row="scenario"
      panels={[{ value: 'implied_MAC_median', lo: 'implied_MAC_p25', hi: 'implied_MAC_p75', label: 'MAC that reconciles Addis HIPS with FTIR OC (m²/g; median, IQR)', reference: 10 }]} labelWidth={170}
      title="If Addis had Adama's OC/EC — the reconciling MAC would be unphysical"
      subtitle="Per Addis filter, MAC = Fabs × r / OC_ftir for Adama's TOR OC/EC r (5 quartz filters, Jul–Aug 2024). Values near 47 m²/g are far outside any EC MAC (~4–13), so at least one holds: Addis OC/EC is much lower than Adama's, much of Addis Fabs is not EC, or FTIR OC is low at Addis."
      provenance={provenance(data, ['adama_scenarios'])} />

    <ImpliedMac rows={concRows} scenarios={rows(data, 'adama_scenarios')} provenance={provenance(data, ['adama_scenarios'], 'Per-filter MACs computed here from the gallery rows (OC (FTIR), HIPS Fabs) as ftir_16 §3 does.')} />

    <Figure kind="table" id="mac-chemspec" data={rows(data, 'chemspec')}
      columns={[{ key: 'n base filters', format: 'int' }, { key: 'r (ChemSpec EC vs Fabs/10)', format: 'f3' }, { key: 'median ChemSpec EC / Fabs', format: 'f3' }, { key: 'implied MAC', label: 'Implied MAC (m²/g)', format: 'f2' }]}
      title="SPARTAN's public ChemSpec carbon at Addis is our own two methods again — not a tie-breaker"
      subtitle="Base-filter join of ChemSpec_EC_PM2.5 to HIPS Fabs at ETAD. The public EC is the FTIR EC (ftir_27), so this table is FTIR against HIPS once more; the public BC is the one that is Fabs ÷ 10. Both identities are drawn live under Protocol review → Adama TOR study."
      provenance={provenance(data, ['chemspec'])} />

    <Figure kind="table" id="mac-power" data={rows(data, 'power')}
      columns={[{ key: 'season', label: 'Season' }, { key: 'n_days_available', label: 'Filters', format: 'int' }, { key: 'median_Fabs', label: 'Median Fabs (Mm⁻¹)', format: 'f2' },
        { key: 'median_EC_at_MAC6', label: 'EC at MAC 6', format: 'f2' }, { key: 'median_EC_at_MAC10', label: 'EC at MAC 10', format: 'f2' },
        { key: 'median_z_per_day', label: 'σ per quartz day', format: 'f2' }, { key: 'days_for_5sigma_at_half_signal', label: 'Days for 5σ at half signal', format: 'int' }]}
      title="A quartz TOR campaign decides it — about 12 days per season"
      subtitle="TOR uncertainty 10 % + 0.3 µg/m³. One co-located day separates MAC 6 from MAC 10 by about 3σ; systematics, not statistics, set the size, so spread days across seasons."
      provenance={provenance(data, ['power'])} />
  </>
}

/** what the Filters panel's choices leave out, said once under each chart */
function viewNote(view: MacView, extra = '') {
  const parts = [
    view.unsaved.length ? `${view.unsaved.map((m) => FIT_STYLE[m].label).join(', ')}: the explorer saved Deming and OLS fits only.` : '',
    !view.fits.length ? 'No saved fit is selected under Regression fits (Deming or OLS), so no lines are drawn.' : '',
    extra,
  ].filter(Boolean)
  return parts.length ? <Note>{parts.join(' ')}</Note> : null
}
/** the set a site is scored on: the chosen one, or all pairs where the explorer has no fixed cohort for it (only Addis has one) */
const setFor = (run: CalibRun | undefined, set: EvalSet): EvalSet => (run?.metrics.some((m) => m.evaluation_set === set) ? set : 'all')
/** a run's saved fit for exactly this set and MAC (metricRow falls back to another row, which would mislabel it) */
const fitAt = (run: CalibRun | undefined, set: EvalSet, mac: number) => run?.metrics.find((m) => m.evaluation_set === set && m.MAC === mac) ?? null
const setLabel = (set: EvalSet, run: CalibRun | undefined, counted?: number) => {
  const n = fitAt(run, set, 10)?.n
  const left = counted !== undefined && n !== undefined && counted < n ? `, ${counted} counted` : ''
  return set === 'fixed' ? `the fixed ${n ?? ''}-filter cohort${left}`.replace('  ', ' ') : `all pairs${n ? ` (n = ${n}${left})` : ''}`
}

/** a run's filters in the set that Samples leaves in view, as the explorer scored them: Fabs, prediction and id */
function evalSet(run: CalibRun, set: EvalSet, inView: MacView['inView']) {
  const out: { id: string | undefined; fabs: number; y: number }[] = []
  run.eval.ref.forEach((fabs, i) => {
    const y = run.eval.pred[i]
    if ((set === 'fixed' && !run.eval.fixed[i]) || !Number.isFinite(fabs) || !Number.isFinite(y) || !inView(run.target, run.eval.date?.[i])) return
    out.push({ id: run.eval.id[i] ?? undefined, fabs, y })
  })
  return out
}
/**
 * The saved MAC 10 fit refitted on the filters that count under Filters → excluded (common/explorerFit: on the
 * explorer's own set it is the saved row), so the lines follow the setting as the points do.
 */
function countedFit(filters: ReturnType<typeof evalSet>, counts: (id: string | undefined) => boolean, lambda10: number): ExplorerFit | null {
  const use = filters.filter((f) => counts(f.id))
  return explorerFit(use.map((f) => f.fabs), use.map((f) => f.y), lambda10)
}
/** the note under a chart whose lines are refitted: how many of the explorer's filters do not count */
const refitNote = (nOut: number) => (nOut > 0
  ? `${nOut} of the explorer's evaluation filters ${nOut === 1 ? 'is' : 'are'} excluded (Filters → excluded) and left out of the refitted lines; with Include (and nothing excluded by hand) they are the explorer's saved fits.`
  : '')

/**
 * Every calibration on the 1:1 plane at one MAC: FTIR EC against HIPS Fabs/MAC, one saved fit line per calibration and
 * fit, one panel per site picked in the Filters panel. A calibration whose line follows the diagonal is self-consistent
 * at that MAC; another MAC rotates every line about its own intercept. The legend hides a calibration, and pointing at
 * one fades the rest and draws its filters.
 */
function MacOneToOne({ runs, view }: { runs: CalibRunsFile; view: MacView }) {
  const gallery = useMac()
  // the gallery's MAC (Plot → units), never a per-chart choice: the lines (gallery.slope) and the points share it
  const mac = gallery.mac
  const lg = useLegend()
  const counts = useCountedFilter()
  const colours = useColourScheme('mac-sweep', 'categorical', 'Tableau 10')
  const presets = runs.presets.filter((p) => runs.runs.some((r) => r.preset === p.key && view.targets.includes(r.target)))
  const presetColour = categoricalScale(colours.name, presets.map((p) => p.key), colours.reverse)
  const colour = new Map(presets.map((p) => [p.key, presetColour(p.key)]))
  const fade = (c: string, label: string) => { const k = lg.dim(label); return k === 1 ? c : d3.color(c)?.copy({ opacity: k }).formatRgb() ?? c }
  const panels = view.targets.map((t) => {
    const lines: CrossLine[] = [], points: CrossPoint[] = [], extent: number[] = [0]
    const set = setFor(runs.runs.find((r) => r.target === t), view.set)
    let nOut = 0, nCounted: number | undefined, nShown = 0
    for (const p of presets) {
      const run = runs.runs.find((r) => r.preset === p.key && r.target === t)
      if (!run || !fitAt(run, set, 10)) continue
      // the saved MAC 10 fit, refitted on the filters that count and re-expressed at this MAC: slope × MAC/10,
      // intercept unchanged (the explorer's 6 and 17 rows agree)
      const filters = evalSet(run, set, view.inView)
      const m = countedFit(filters, counts, gallery.lambda10)
      nOut = Math.max(nOut, filters.filter((f) => !counts(f.id)).length); nCounted ??= m?.n ?? 0; nShown = Math.max(nShown, filters.length)
      const name = presetName(p)
      for (const f of filters) {
        // the axes take every filter in the set, so a filter Mark draws as × is inside them
        extent.push(f.fabs / mac, f.y)
        if (lg.hover === name) points.push({ x: f.fabs / mac, y: f.y, color: colour.get(p.key)!, id: f.id, tip: [f.id ?? '', name, `Fabs/${mac} ${f2(f.fabs / mac)}`, `FTIR EC ${f2(f.y)}`] })
      }
      if (!lg.show(name) || !m) continue
      for (const est of view.fits) {
        const fit = lineOf(m, est), slope = gallery.slope(fit?.slope, 10), intercept = fit?.intercept ?? null
        if (slope == null || intercept == null) continue
        extent.push(intercept)
        lines.push({ slope, intercept, color: fade(colour.get(p.key)!, name), dash: FIT_STYLE[est].dash, method: est, stats: null, label: `${name} · ${FIT_STYLE[est].label}` })
      }
    }
    const hi = Math.max(...extent) * 1.05, lo = Math.min(0, ...extent) - (Math.min(0, ...extent) < 0 ? 0.5 : 0)
    return { t, set, lines, points, nOut, nCounted, nShown, domain: [lo, hi] as [number, number] }
  }).filter((pn) => pn.nShown > 0)
  const first = runs.runs.find((r) => r.target === (panels[0]?.t ?? view.targets[0]))
  const nOut = Math.max(0, ...panels.map((pn) => pn.nOut))
  const allOnly = panels.filter((pn) => pn.set !== view.set).map((pn) => siteName(runs, pn.t))
  return (
    <ChartFrame id="mac-sweep" equations={<MacEquations local />} title={`Every calibration at MAC ${mac} — on the 1:1 plane`}
      subtitle={`FTIR EC against HIPS Fabs ÷ ${mac}, with each calibration's fit on ${setLabel(setFor(first, view.set), first, panels[0]?.nCounted)}, for the sites picked in the Filters panel. A calibration self-consistent at this MAC follows the dashed 1:1 line. Change the MAC under Plot → units: x rescales, so every line rotates about its own intercept, which never moves. The MAC decides which calibration is self-consistent (slope 1), never the offset. Fits follow Regression fits in the Filters panel (Deming dashed long, OLS solid); point at a calibration in the legend to see its filters.`}
      provenance={<>Stands in for ftir_19 (MAC fix across every setup) on the gallery's explorer presets and sites. Fits: <code>calibration_runs.json</code> runs[].metrics at MAC 10 (<code>gallery/data/export_calibration_runs.py</code>), refitted here from runs[].eval on the filters that count (common/explorerFit: on the explorer's own set, its saved rows), slopes re-expressed at the chosen MAC (lib/mac).</>}
      controls={colours.picker}>
      {!panels.length ? <Empty>{NO_EVAL}</Empty> : <>
      <FacetGrid items={panels} minCell={300} maxCols={3} render={(pn) => <div>
        {(panels.length > 1 || pn.set !== view.set) && <p className="facet-title">{siteName(runs, pn.t)}{pn.set !== view.set ? ' · all pairs' : ''}</p>}
        <Crossplot title="" points={pn.points} xLabel={`HIPS Fabs / ${mac} (µg/m³)`} yLabel="FTIR EC (µg/m³)" fit={false} grouping="none" extraLines={pn.lines} domain={pn.domain} maxSide={460} />
      </div>} />
      <Legend {...lg.props} items={presets.map((p) => ({ label: presetName(p), color: colour.get(p.key)!, shape: 'line' }))} />
      </>}
      {viewNote(view, [allOnly.length ? `The explorer has a fixed cohort for Addis only: ${allOnly.join(', ')} ${allOnly.length > 1 ? 'are' : 'is'} drawn on all pairs.` : '', refitNote(nOut)].filter(Boolean).join(' '))}
    </ChartFrame>
  )
}

/** ftir_19's pivot figure for one calibration: the same filters at Fabs/10 and Fabs/6, both saved fits meeting at x = 0. */
function MacPivot({ runs, view }: { runs: CalibRunsFile; view: MacView }) {
  const target = view.targets[0]
  const presets = runs.presets.filter((p) => runs.runs.some((r) => r.preset === p.key && r.target === target))
  const o = useChartOptions('mac-pivot', [
    { key: 'preset', label: 'Calibration', style: 'select', default: 'ocec800_airspec', choices: presets.map((p) => ({ value: p.key, label: presetName(p) })) },
  ])
  const run = runs.runs.find((r) => r.preset === o.values.preset && r.target === target)
  const set = setFor(run, view.set)
  // MAC 10 against the reader's MAC, or against 6 while the reader is at 10
  const gallery = useMac()
  const alt = gallery.mac !== 10 ? gallery.mac : 6
  const counts = useCountedFilter()
  // the saved MAC 10 fit refitted on the filters that count (the points follow the same rule in Crossplot)
  const filters = run && fitAt(run, set, 10) ? evalSet(run, set, view.inView) : []
  const m10 = countedFit(filters, counts, gallery.lambda10)
  const nOut = filters.length - (m10?.n ?? filters.length)
  const points: CrossPoint[] = []
  for (const { id, fabs, y } of filters) {
    points.push({ x: fabs / 10, y, color: MAC10, id, tip: [id ?? '', `Fabs/10 ${f2(fabs / 10)}`, `FTIR EC ${f2(y)}`] })
    points.push({ x: fabs / alt, y, color: MAC6, hollow: true, id, tip: [id ?? '', `Fabs/${alt} ${f2(fabs / alt)}`, `FTIR EC ${f2(y)}`] })
  }
  const line = (m: ExplorerFit | null, mac: number, color: string, est: Estimator): CrossLine[] => {
    // the saved MAC 10 fit at `mac`: slope × mac/10, intercept unchanged
    const fit = lineOf(m, est), slope = slopeAt(fit?.slope, mac, 10), intercept = fit?.intercept ?? null
    return slope == null || intercept == null ? [] : [{ slope, intercept, color, dash: FIT_STYLE[est].dash, method: est, stats: null, label: `MAC ${mac} ${FIT_STYLE[est].label}: ${f2(slope)}x ${signed(intercept)}` }]
  }
  const lines = view.fits.flatMap((est) => [...line(m10, 10, MAC10, est), ...line(m10, alt, MAC6, est)])
  const ints = lines.map((l) => l.intercept)
  const hi = Math.max(0, ...points.map((p) => Math.max(p.x, p.y))) * 1.05
  const lo = Math.min(0, ...ints) - 0.5
  return (
    <ChartFrame id="mac-pivot" equations={<MacEquations local />} title="One calibration, two MACs — the line pivots on its intercept"
      subtitle={`${siteName(runs, target)}, ${setLabel(set, run, m10?.n)}. Filled points: x = Fabs/10; hollow: the same filters at Fabs/${alt} (${gallery.mac !== 10 ? 'the MAC set under Plot → units' : 'MAC 6, until another MAC is set under Plot → units'}; the cloud stretches by 10/${alt}). Both fits are drawn back to x = 0, where they meet: the axes run below zero so the shared intercept is visible. Dashed grey is 1:1, where a self-consistent calibration and MAC pairing would lie. Site, filters and fits follow the Filters panel.`}
      provenance={<>Stands in for ftir_19 §2 and ftir_31 §1.11 (the pivot redone with Deming). Points: <code>calibration_runs.json</code> (explorer eval); fits: its saved MAC 10 metrics, refitted here on the filters that count (common/explorerFit; on the explorer's own set, the saved rows, whose MAC 6 rows the pivot reproduces).</>}
      controls={o.controls()}>
      {run && filters.length ? <>
        <Crossplot title="" points={points} xLabel="HIPS Fabs / MAC (µg/m³)" yLabel="Predicted FTIR EC (µg/m³)" fit={false} grouping="none" extraLines={lines} domain={[lo, hi]} maxSide={520} />
        <Key items={[{ label: 'Fabs/10 (filled), fit at MAC 10', color: MAC10 }, { label: `Fabs/${alt} (hollow), fit at MAC ${alt}`, color: MAC6, kind: 'hollow' }, { label: '1:1', color: INK.identity, kind: 'dash' }]} />
        {lines.length > 0 && <p className="legend-note">{lines.map((l) => l.label).join(' · ')}; R² {f2(m10?.R2)} at both.</p>}
      </> : <Empty>{run ? NO_EVAL : `No ${siteName(runs, target)} run for this calibration.`}</Empty>}
      {viewNote(view, [view.targets.length > 1 ? `With several sites picked, this shows the first: ${siteName(runs, target)}.` : '',
        set !== view.set ? `${siteName(runs, target)} has no fixed cohort in the explorer, so it is drawn on all pairs.` : '', refitNote(nOut)].filter(Boolean).join(' '))}
    </ChartFrame>
  )
}

/** ftir_19's per-filter columns: which setup each prediction column is (the notebook's order and names) */
const SETUP_COLUMNS: [string, string][] = [
  ['EC_deployed_ugm3', 'Deployed SPARTAN'], ['EC_smoke_906_ugm3', 'Biomass-smoke (906)'], ['EC_smoke_shape_300_ugm3', 'Ethiopia-shaped smoke (300)'],
  ['EC_analog_raw_first_ugm3', 'Spectral analogs (400)'], ['EC_lowest_ocec_800_ugm3', 'Lowest-OC/EC (800)'], ['lowest-OCEC 800, AIRSpec df1=6', 'Lowest-OC/EC + AIRSpec'],
]
const SWEEP_MACS = d3.range(4, 20.01, 0.25)

/**
 * ftir_19's six setups refitted in the browser from its per-filter table (addis_predictions_all_setups.csv):
 * OLS of each setup's EC on Fabs/MAC over the fixed 190-filter cohort, as the notebook did, at MAC 10 and at
 * the MAC set under Plot → units. At MAC 10 and 6 the refit reproduces the notebook's table to its printed digits.
 * The sweep shows how far each setup's RMSE against Fabs/MAC moves as the MAC does, and where its slope is 1.
 */
function SetupsAtMac({ rows: filters, saved, runs, provenance: prov }: { rows: Row[]; saved: Row[]; runs: CalibRunsFile; provenance: React.ReactNode }) {
  const { mac } = useMac()
  const o = useChartOptions('mac-ftir19', [
    { key: 'cohort', label: 'Filters', default: 'fixed', choices: [{ value: 'fixed', label: 'Fixed 190-filter cohort' }, { value: 'all', label: 'All with Fabs' }] },
    { key: 'view', label: 'Show', default: 'table', choices: [{ value: 'table', label: 'Table' }, { value: 'rmse', label: 'RMSE by MAC' }, { value: 'slope', label: 'Slope by MAC' }] },
  ])
  const colours = useColourScheme('mac-ftir19', 'categorical', 'Tableau 10')
  // each setup keeps its colour whichever columns the table has
  const setupColour = useMemo(() => categoricalScale(colours.name, SETUP_COLUMNS.map(([, name]) => name), colours.reverse), [colours.name, colours.reverse])
  // ftir_19's filters in the chosen cohort, of which the fits use those that count under Filters → excluded
  const inCohort = useMemo(() => filters.filter((r) => (o.values.cohort === 'all' || r.in_fixed_phase2_cohort === true) && num(r.Fabs) != null), [filters, o.values.cohort])
  // ftir_19's table has no dates: every one of its 239 filters is in the explorer's Addis eval, which gives its date
  const dates = useMemo(() => evalDates(runs.runs.find((r) => r.target === 'addis')?.eval ?? { id: [] }), [runs])
  const placeOf = useCallback((r: (typeof inCohort)[number]) => {
    const id = String(r.ExternalFilterId ?? ''), date = dates.get(baseId(id))
    return date ? { id: id || null, site: ADDIS, code: 'ETAD', date } : null
  }, [dates])
  const split = useSampleSplit(inCohort, placeOf)
  const narrowed = split.counted.length + split.nOut < inCohort.length
  const setups = useMemo(() => {
    const use = split.counted
    return SETUP_COLUMNS.filter(([col]) => use.some((r) => num(r[col]) != null)).map(([col, name]) => {
      const pairs = use.flatMap((r) => { const y = num(r[col]); return y == null ? [] : [[num(r.Fabs)!, y] as const] })
      const at = (m: number) => {
        const xs = pairs.map(([f]) => f / m), ys = pairs.map(([, y]) => y)
        const st = regression(xs, ys)
        return { slope: st?.slope ?? null, intercept: st?.intercept ?? null, r2: st?.r2 ?? null,
          rmse: xs.length ? Math.sqrt(d3.mean(xs, (x, k) => (ys[k] - x) ** 2)!) : null }
      }
      const s10 = at(10)
      return { name, color: setupColour(name), n: pairs.length, s10, here: at(mac), at,
        // the MAC at which this setup's slope against Fabs/MAC is 1 (slope scales with MAC)
        unity: s10.slope ? 10 / s10.slope : null }
    })
  }, [split, mac, setupColour])
  const savedBy = new Map(saved.map((r) => [String(r.setup), r]))
  const table: Row[] = setups.map((s) => ({ setup: s.name, n: s.n, intercept: s.s10.intercept, slope10: s.s10.slope, slopeHere: s.here.slope, r2: s.s10.r2,
    rmse10: s.s10.rmse, rmseHere: s.here.rmse, unity: s.unity, notebook: num(savedBy.get(s.name)?.['slope @ MAC 10']) }))
  // the reader's-MAC columns only when the reader is off MAC 10
  const here = mac !== 10
  const columns: [string, (r: Row) => string][] = [
    ['Setup', (r) => String(r.setup)], ['n', (r) => fmt(r.n, 0)], ['Intercept', (r) => f2(r.intercept)], ['Slope @ MAC 10', (r) => f2(r.slope10)],
    ...(here ? [[`Slope @ MAC ${mac}`, (r: Row) => f2(r.slopeHere)] as [string, (r: Row) => string]] : []),
    ['R²', (r) => fmt(r.r2, 3)], ['RMSE @ MAC 10', (r) => f2(r.rmse10)],
    ...(here ? [[`RMSE @ MAC ${mac}`, (r: Row) => f2(r.rmseHere)] as [string, (r: Row) => string]] : []),
    ['MAC for slope 1', (r) => f2(r.unity)],
  ]
  const sweep = (key: 'rmse' | 'slope') => setups.map((s) => ({ id: s.name, label: s.name, color: s.color, marks: false,
    points: SWEEP_MACS.map((m) => { const v = key === 'rmse' ? s.at(m).rmse : s.s10.slope != null ? s.s10.slope * (m / 10) : null
      return { x: m, y: v, tip: [s.name, `MAC ${fmt(m, 2)}`, `${key === 'rmse' ? 'RMSE' : 'slope'} ${f2(v)}`] } }) }))
  return (
    <ChartFrame id="mac-ftir19" title={`ftir_19's six setups at MAC ${mac} — refitted from its per-filter predictions`}
      subtitle={`OLS of each setup's Addis EC on HIPS Fabs ÷ MAC (ftir_19's fit), on ${o.values.cohort === 'fixed' ? 'the fixed 190-filter cohort' : 'every filter with Fabs'}${narrowed ? `, the ${split.counted.length + split.nOut} of them in these Samples` : ''}${split.nOut ? ` less the ${split.nOut} excluded (Filters → excluded)` : ''}. The MAC is the one set under Plot → units; at MAC 10 and 6, on the notebook's filters (Filters → excluded: Include, nothing excluded by hand), this reproduces its table. Intercept and R² do not depend on the MAC; the slope scales with it, so each setup has one MAC at which it is self-consistent (slope 1, last column). RMSE against Fabs/MAC moves only as a re-expression of that slope, so R² cannot arbitrate the MAC. Includes the deployed SPARTAN calibration, which the explorer presets do not.`}
      provenance={prov} controls={<>{o.controls()}{o.values.view !== 'table' && colours.picker}</>}>
      {!split.counted.length ? <Empty>{NO_ADDIS}</Empty> : o.values.view === 'table'
        ? <div style={{ overflowX: 'auto' }}><table className="census-table">
            <thead><tr>{columns.map(([h]) => <th key={h} style={{ textTransform: 'none', letterSpacing: 0 }}>{h}</th>)}</tr></thead>
            <tbody>{table.map((r) => <tr key={String(r.setup)}>
              <td>{String(r.setup)}</td>
              {columns.slice(1).map(([h, v]) => <td key={h} style={{ textAlign: 'right', fontVariantNumeric: 'tabular-nums' }}>{v(r)}</td>)}
            </tr>)}</tbody>
          </table></div>
        : <SweepPlot series={sweep(o.values.view === 'rmse' ? 'rmse' : 'slope')} xLabel="MAC (m²/g)" yLabel={o.values.view === 'rmse' ? 'RMSE against Fabs/MAC (µg/m³)' : 'Slope against Fabs/MAC'}
            include={[0]} reference={o.values.view === 'slope' ? 1 : undefined} height={300}
            xMarkers={[{ at: 6, label: 'MAC 6', color: MAC6 }, { at: 10, label: 'MAC 10', color: MAC10 }, ...(mac !== 6 && mac !== 10 ? [{ at: mac, label: `Filters: ${mac}`, color: INK.text }] : [])]} />}
      {o.values.view !== 'table' && split.counted.length > 0 && <Key items={setups.map((s) => ({ label: s.name, color: s.color, kind: 'line' as const }))} />}
      <ExcludedNote count={split.marked.length} />
    </ChartFrame>
  )
}

/** ftir_16's population: the filters its ChemSpec cross-check joined (ChemSpec EC, HIPS Fabs), with FTIR OC */
type ImpliedSet = 'ftir16' | 'all'
const plural = (n: number) => `${n} filter${n === 1 ? '' : 's'}`
/** the sites of some rows, in words: Addis alone reads as the notebooks do, several by name */
const sitesIn = (rs: readonly FilterRow[]) => {
  const codes = [...new Set(rs.map((r) => r.code))], names = [...new Set(rs.map((r) => r.site))]
  return { addisOnly: codes.length === 1 && codes[0] === 'ETAD', name: codes.length === 1 && codes[0] === 'ETAD' ? 'Addis' : names.join(', ') }
}

/**
 * ftir_16 §3 (cell 7) per filter: if a site had Adama's TOR OC/EC r, TOR-consistent EC = OC_ftir / r and the MAC that
 * reconciles HIPS with it is Fabs × r / OC_ftir. Nothing in that is particular to Addis, so it is computed from the
 * gallery rows in view at any site (it follows the sites, filters, seasons and exclusions), for each of the notebook's
 * three Adama ratios, against the reader's MAC. The ratio stays Ethiopia's: Adama's five quartz filters, the only
 * thermal OC/EC there is for it, so at another site it is a what-if, not that site's OC/EC. ftir_16's own numbers are
 * Addis's, and are set against the chart only there.
 */
function ImpliedMac({ rows: all, scenarios, provenance: prov }: { rows: FilterRow[]; scenarios: Row[]; provenance: React.ReactNode }) {
  const { mac } = useMac()
  const o = useChartOptions('mac-implied', [
    { key: 'scenario', label: 'Adama OC/EC', default: 'Adama median', choices: scenarios.map((r) => ({ value: String(r.scenario), label: `${String(r.scenario).replace(/ \(.*\)$/, '')} (${f2(r.adama_OC_EC)})` })) },
    { key: 'set', label: 'Filters', default: 'ftir16', choices: [{ value: 'ftir16', label: 'As ftir_16 (with ChemSpec EC)' }, { value: 'all', label: 'All with OC and Fabs' }] },
  ])
  const set = o.values.set as ImpliedSet
  // ftir_16 joined on its ChemSpec cross-check, so its 175 filters are those with ChemSpec EC too
  const used = useMemo(() => all.filter((r) => (rowNum(r, 'OC (FTIR)') ?? 0) > 0 && rowNum(r, 'HIPS Fabs') !== null
    && (set === 'all' || rowNum(r, 'EC (ChemSpec FTIR)') !== null)), [all, set])
  const { addisOnly, name } = sitesIn(used)
  const summary = scenarios.map((s) => {
    const ratio = num(s.adama_OC_EC) ?? NaN
    const v = used.map((r) => (rowNum(r, 'HIPS Fabs')! * ratio) / rowNum(r, 'OC (FTIR)')!)
    return { s, ratio, v, p25: quantile(v, 0.25), median: quantile(v, 0.5), p75: quantile(v, 0.75) }
  })
  const chosen = summary.find((x) => String(x.s.scenario) === o.values.scenario) ?? summary[1] ?? summary[0]
  if (!chosen || used.length < 5) return (
    <ChartFrame id="mac-implied" title="Implied MAC per filter" provenance={prov} controls={o.controls()}>
      <Empty>Fewer than 5 filters in view carry FTIR OC and HIPS Fabs{set === 'ftir16' ? ' (and ChemSpec EC)' : ''}: pick more sites in the Samples panel or widen its dates and seasons{set === 'ftir16' ? ', or set Filters to All with OC and Fabs' : ''}.</Empty>
    </ChartFrame>
  )
  // the notebook's histogram: 40 bins with the values clipped at 80 m²/g
  const clipped = chosen.v.map((x) => Math.min(x, 80))
  const lo = Math.min(0, d3.min(clipped)!), edges = d3.range(41).map((i) => lo + ((80 - lo) * i) / 40)
  const counts = edges.slice(0, -1).map((e, i) => clipped.filter((x) => x >= e && (i === 39 ? x <= edges[40] : x < edges[i + 1])).length)
  const over = chosen.v.filter((x) => x > 80).length
  const reader = mac !== 6 && mac !== 10 ? [{ at: mac, label: `Filters: MAC ${mac}`, color: INK.text }] : []
  const agree = summary.map((x) => `${String(x.s.scenario).replace(/ \(.*\)$/, '')} ${f2(x.median)} (IQR ${f2(x.p25)}–${f2(x.p75)}${addisOnly ? `; ftir_16 ${f2(x.s.implied_MAC_median)}, ${f2(x.s.implied_MAC_p25)}–${f2(x.s.implied_MAC_p75)}` : ''})`).join('; ')
  return (
    <ChartFrame id="mac-implied" title={addisOnly ? 'Implied MAC per Addis filter — under Adama\'s OC/EC, every filter needs a MAC far above 10' : `Implied MAC per ${name} filter — under Ethiopia's Adama OC/EC`}
      subtitle={`Per ${name} filter, MAC = HIPS Fabs × r / FTIR OC for Adama's TOR OC/EC r = ${f2(chosen.ratio)} (ftir_16 §3${addisOnly ? '' : '; an Ethiopian ratio, here a what-if for every site in view'}), ${used.length} filters in view (${set === 'ftir16' ? 'those ftir_16 joined: with ChemSpec EC, FTIR OC and Fabs' : `every ${name} filter with FTIR OC and Fabs`}); values above 80 m²/g pile into the last bin, as in the notebook. Median (IQR) here${addisOnly ? `, against ftir_16's table on its 175: ${agree}. ${set === 'ftir16' && used.length === 175 ? 'Same filters, so the same numbers to rounding.' : 'A different set of filters, so the numbers differ.'}` : `: ${agree}. ftir_16's table is Addis's, on its 175.`} The MAC set under Plot → units (${mac}) is drawn with MAC 6 and 10; the implied MAC does not depend on it.`}
      provenance={prov} controls={o.controls()}>
      <SweepPlot series={[histogramSeries({ id: 'implied', label: `${name} filters`, color: MAC10, edges, counts,
        tip: (i, c) => [`MAC ${fmt(edges[i], 1)}–${fmt(edges[i + 1], 1)}${i === 39 ? ' (and above)' : ''}`, `${c} filters`] })]}
        xLabel={`Implied MAC (m²/g) under Adama OC/EC ${f2(chosen.ratio)}`} yLabel={`${name} filters`} include={[0]} height={280}
        xMarkers={[{ at: 6, label: 'MAC 6', color: MAC6 }, { at: 10, label: 'MAC 10', color: MAC10 }, ...reader]} />
      <Note>{BASIS_NOTE} {plural(over)} above 80 m²/g {over === 1 ? 'sits' : 'sit'} in the last bin.</Note>
      <ExcludedNote fields={set === 'ftir16' ? ['OC (FTIR)', 'HIPS Fabs', 'EC (ChemSpec FTIR)'] : ['OC (FTIR)', 'HIPS Fabs']} of={(r) => (rowNum(r, 'OC (FTIR)') ?? 0) > 0} />
    </ChartFrame>
  )
}

/**
 * Why a MAC moves the slope and not the intercept, as connected equations (lib/macEquations), from the Addis filters
 * in the closure export: HIPS BC = Fabs ÷ MAC rescales every sum of the Deming fit of FTIR EC on HIPS BC. With λ
 * moving as MAC² (the convention the gallery and the workflow use) the MAC for slope 1 is the same from any starting
 * MAC; held fixed, it drifts with the MAC you start from. The graph's MAC follows the MAC set under Plot → units.
 */
interface LinSlice { mac: number; lambda: number; filters: { hips_bc: number; ftir: number | null }[]; fit_measured: { slope: number; n: number } }
function MacEquations({ local }: { local?: boolean }) {
  const { data } = useExport<LinSlice>('hips_linearise/linearise.json')
  const { mac } = useMac()
  const dag = useMemo(() => {
    if (!data) return null
    const fs = data.filters.filter((f) => f.ftir != null)
    return macGraph({ sums: centredSums(fs.map((f) => f.hips_bc * data.mac), fs.map((f) => f.ftir as number)), mac0: data.mac, lambda0: data.lambda })
  }, [data])
  const values = useMemo(() => ({ mac }), [mac])
  if (!data || !dag) return null
  if (local) return <>
    <p className="eq-hint">Worked example using {data.fit_measured.n} Addis filters with measured HIPS and published FTIR EC. The starting MAC follows the chart.</p>
    <FormulaGraph dag={dag} values={values} label="MAC and the Deming slope at Addis" />
  </>
  return (
    <ChartFrame id="mac-equations" exportable={false}
      provenance={<>Sums from the {data.fit_measured.n} Addis filters with FTIR EC in <code>hips_linearise/linearise.json</code> (HIPS as measured; Deming slope {fmt(data.fit_measured.slope, 3)} at MAC {data.mac}, λ {data.lambda}); <code>lib/macEquations.ts</code>; drawn with wigglystuff’s FormulaDAG (MIT).</>}
      title="Why the MAC moves the slope — and why λ has to move with it"
      subtitle="FTIR EC on HIPS BC at Addis, written out. A MAC rescales HIPS BC = Fabs ÷ MAC and the Deming sums involving HIPS. Left (orange): λ moves with MAC², as the gallery and the closure workflow do, so the MAC that gives slope 1 is a property of the data. With λ fixed (purple), dividing MAC by the slope gives one step. Refit to see whether the slope reaches 1. Drag MAC or λ₀ to explore.">
      <FormulaGraph dag={dag} values={values} label="The Deming slope of FTIR EC on HIPS BC against the MAC" />
    </ChartFrame>
  )
}
