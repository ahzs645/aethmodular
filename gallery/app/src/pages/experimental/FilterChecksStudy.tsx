import { SiteDot } from '@/components/SiteDot'
import { useMemo } from 'react'
import { ChartFrame, ExplainOnly, Note, Segmented } from '@/components/ChartFrame'
import { FindingsList } from '@/components/Findings'
import { Tex } from '@/components/Tex'
import { Legend } from '@/components/Legend'
import { SweepPlot, histogramSeries, type SweepSeries } from '@/components/SweepPlot'
import { f2, fmt } from '@/lib/format'
import { RESEARCH_SERIES } from '@/lib/palettes'
import { INK } from '@/lib/theme'
import { useSearchParam } from '@/lib/url'
import { Forest, Scatter, sourceOf, useXp, type XpBase } from './shared'

/**
 * Delhi placebo and filters above 1:1 (30 Nov 2026): two checks on SPARTAN's own filters after Ann's 24 Nov meeting.
 * C1: why FTIR EC ÷ PM2.5 rises with sampled volume at Delhi (mass offset, FTIR, or period and composition), and whether
 * the Delhi HIPS loading result survives. C2: how many Addis and Delhi filters sit above 1:1 / the IMPROVE curve, against
 * how many measurement error and real spread alone put there. gallery/data/export_spartan_filter_checks.py; notebook
 * research/improve_hips_offset/spartan_filter_checks_20261130.ipynb.
 */

type Num = number | null
interface Reg { ratio: string; num: string; den: string; group: 'hips' | 'placebo' | 'placebo_nv' | 'ec_vs'; spec: string; spec_label: string; n: number; b_V: number; se_V: number; b_C: number; se_C: number; expected: number }
interface Blanks { n: number; median: number; mean: number; q25: number; q75: number; max: number; values: number[]; n_above_c_star: number | null; network_n: number; network_median: number
  placebo_at_median: { b_V: number; se_V: number }; placebo_at_mean: { b_V: number; se_V: number }; hips_pm_at_median: { b_V: number; se_V: number }; hips_pm_at_mean: { b_V: number; se_V: number } }
interface PmOffset { c_grid: number[]; curves: Record<string, { b_V: Num[]; se_V: Num[] }>; c_star: Num; c_lo: Num; c_hi: Num; blanks: Blanks | null
  filter_mass: { median: number; p5: number; p95: number; by_run: Record<string, number> } }
interface NovTest { ratio: string; diff_log: number; factor: number; p_exact: number; n_perm: number; expected_from_tau?: number }
interface AethFit { key: string; label: string; n: number; slope: number; lo: number; hi: number; ols: number; r: number }
interface AethPt { id: string; date: string; V: number; bc: number; ec: number; fabs: number; tau: number; pm: number }
interface Sim { site: string; truth: 'improve' | 'site'; ec_error: 'phoenix' | 'wide'; view: string; subset: 'all' | 'heavy'; observed: number; sim_median: number; sim_lo: number; sim_hi: number; p_at_least: number; p_at_most: Num; hist: number[] | null }
interface SiteC2 { site: string; code: string; n: number; n_heavy: number; a_site: number; a_ratio: number; resid_sd: number; implied_real_spread: number; tau_median: number
  observed: Record<string, { all: number; heavy: number }>; points: { id: string[]; tau: number[]; ec: number[]; V: number[]; L: number[]; resid: number[]; season: string[]; lot: (string | null)[] } }
interface Dist { site: string; key: string; label: string; kind: 'num' | 'cat'; n: number; rho?: number; p: Num; median_above?: number; median_below?: number; mechanical?: boolean
  groups?: { level: string; n: number; share_above: number; median_resid: number }[] }
interface ChecksData extends XpBase {
  settings: { tau_inf: number; a_per_ug: number; mac: number; heavy_tau: number; seed: number; n_sim: number; ec_error: number; fabs_error: number; real_spread: number; ec_error_wide: number; bundle: string | null }
  delhi: { n: number; n_with_ec: number; by_run_with_ec: Record<string, number>; nov_12h: string[]; regressions: Reg[]; pm_offset: PmOffset
    ec_offset: { e_star: Num; ec_on_filter: { median: number; p5: number; p95: number }; mdl_ug_per_filter: number; mdl_ugm3: number }
    november: { n_12h: number; n_6h: number; ids_12h: string[]; tests: NovTest[] }
    aeth: { n: number; hours: number[]; first: string; last: string; volume_range: [number, number]; aeth_last_day: string; fits: AethFit[]; expected_hips_slope: number; ec_on_filter: [number, number]; points: AethPt[] } }
  above: { sites: SiteC2[]; sims: Sim[]; distinguishing: Dist[]; views: { key: string; label: string }[] }
}

const source = sourceOf('FilterChecksStudy')
const runLine = (d: ChecksData) => `export_spartan_filter_checks.py · ${d.generated.slice(0, 10)} · spartan_filter_checks_20261130.ipynb`
const pm = (v: number, se: number) => `${v >= 0 ? '+' : '−'}${f2(Math.abs(v))} ± ${f2(se)}`
const reg = (d: ChecksData, num: string, den: string, spec = 'month') => d.delhi.regressions.find((r) => r.num === num && r.den === den && r.spec === spec)
const sim = (d: ChecksData, site: string, view: string, subset: string, truth = 'site', ec = 'phoenix') =>
  d.above.sims.find((s) => s.site === site && s.view === view && s.subset === subset && s.truth === truth && s.ec_error === ec)
const range = (s?: Sim) => (s ? `${fmt(s.sim_median, 0)} [${fmt(s.sim_lo, 0)}, ${fmt(s.sim_hi, 0)}]` : '?')

export function FilterChecksStudy() {
  const { data, state } = useXp<ChecksData>('spartan_filter_checks', 'Delhi placebo and filters above 1:1')
  if (!data) return <>{state}</>
  return <>
    <Findings d={data} />
    <Coefficients d={data} />
    <MassOffset d={data} />
    <November d={data} />
    <DelhiAeth d={data} />
    <AboveCounts d={data} />
    <WhatDiffers d={data} />
  </>
}

function Findings({ d }: { d: ChecksData }) {
  const pl = reg(d, 'ec', 'pm'), plNv = reg(d, 'ec', 'pmnv'), ecOc = reg(d, 'ec', 'oc'), ecK = reg(d, 'ec', 'K')
  const hEc = reg(d, 'fabs', 'ec'), hNv = reg(d, 'fabs', 'pmnv'), hDrop = reg(d, 'fabs', 'ec', 'drop_nov12'), hPmDrop = reg(d, 'fabs', 'pm', 'drop_nov12')
  const po = d.delhi.pm_offset, b = po.blanks, nov = d.delhi.november, svf = nov.tests.find((t) => t.ratio.startsWith('semi'))
  const novH = nov.tests.find((t) => t.ratio === 'HIPS Fabs ÷ FTIR EC')
  const a = d.delhi.aeth, aEc = a.fits.find((f) => f.key === 'ec'), aH = a.fits.find((f) => f.key === 'fabs')
  const [ad, dl] = d.above.sites
  const adU = sim(d, 'Addis Ababa', 'unbent_site', 'heavy'), dlU = sim(d, 'Delhi', 'unbent_site', 'heavy')
  const adSd = sim(d, 'Addis Ababa', 'resid_sd', 'all'), dlSd = sim(d, 'Delhi', 'resid_sd', 'all')
  return (
    <ExplainOnly>
      <ChartFrame id="fc-findings" title="Delhi placebo and filters above 1:1: short answers" exportable={false}>
        <FindingsList note={<>{runLine(d)}. b<sub>V</sub>: change in log(ratio) per log(sampled volume) in the same month, standard errors clustered by month (the 24 Nov regression). <Tex>\tau</Tex>: HIPS optical depth, Fabs × volume ÷ 353. <Tex>a</Tex>: absorption per µg of EC (0.0372 /µg, IMPROVE); <Tex>L</Tex>: EC on the filter (FTIR EC × volume); <Tex>{String.raw`\tau_\infty`}</Tex>: the ceiling of <Tex>{String.raw`\tau = aL/(1 + aL/\tau_\infty)`}</Tex>, 2.26.</>}>
          <li><strong>The Delhi placebo is composition, not a mass offset and not FTIR.</strong> The 12 h against 6 h contrast rests on 1 and 3 November 2025 against the 6 h filters from 8 November, when Delhi’s winter ammonium nitrate and chloride arrive: their share of PM₂.₅ doubles (factor {svf ? f2(1 / svf.factor) : '?'}, exact p {svf ? f2(svf.p_exact) : '?'}). Taking them out of PM₂.₅ cuts the placebo from {pl ? pm(pl.b_V, pl.se_V) : '?'} to {plNv ? pm(plNv.b_V, plNv.se_V) : '?'}; FTIR OC and XRF K rise against PM₂.₅ with EC.</li>
          <li><strong>Not a mass offset.</strong> Zeroing the placebo needs {fmt(po.c_star, 0)} µg [{fmt(po.c_lo, 0)}, {fmt(po.c_hi, 0)}] on every filter; Delhi’s {b?.n ?? '?'} field blanks gained a median {b ? fmt(b.median, 1) : '?'} µg and {b?.n_above_c_star ?? '?'} reaches it. Subtracting the median blank moves the placebo only to {b ? pm(b.placebo_at_median.b_V, b.placebo_at_median.se_V) : '?'}. And the species ÷ PM₂.₅ ratios go both ways (carbon, K and S up, nitrate and chloride down), which an offset in PM₂.₅ cannot do.</li>
          <li><strong>Not FTIR.</strong> FTIR EC keeps step with FTIR OC ({ecOc ? pm(ecOc.b_V, ecOc.se_V) : '?'}) and XRF K ({ecK ? pm(ecK.b_V, ecK.se_V) : '?'}); an FTIR offset would have to be {fmt(d.delhi.ec_offset.e_star, 1)} µg per filter, four times the detection limit. Against the Delhi aethalometer (23 filters, all 12 h) FTIR EC is proportional (log-log {aEc ? `${f2(aEc.slope)} [${f2(aEc.lo)}, ${f2(aEc.hi)}]` : '?'}) while HIPS bends ({aH ? `${f2(aH.slope)} [${f2(aH.lo)}, ${f2(aH.hi)}]` : '?'}, the IMPROVE curve expects {f2(a.expected_hips_slope)}).</li>
          <li><strong>The HIPS result keeps its sign, not its precision.</strong> With the placebo’s cause removed HIPS still falls with volume (against PM₂.₅ without NH₄NO₃/Cl {hNv ? pm(hNv.b_V, hNv.se_V) : '?'}, against FTIR EC {hEc ? pm(hEc.b_V, hEc.se_V) : '?'}). But without the two 12 h November filters the errors are {hDrop ? f2(hDrop.se_V) : '?'} (FTIR EC) and {hPmDrop ? f2(hPmDrop.se_V) : '?'} (PM₂.₅), and inside November HIPS ÷ FTIR EC is {novH ? `${fmt(100 * (1 - novH.factor), 0)} % lower on the 12 h filters, exact p ${f2(novH.p_exact)}` : '?'}. Delhi’s run lengths are consistent with a loading effect; they do not measure it.</li>
          <li><strong>Filters above 1:1 are scatter.</strong> Around each site’s own curve the scatter is smaller than measurement error plus IMPROVE’s real spread give (Addis {f2(ad.resid_sd)} against {adSd ? `${f2(adSd.sim_median)} [${f2(adSd.sim_lo)}, ${f2(adSd.sim_hi)}]` : '?'}, Delhi {f2(dl.resid_sd)} against {dlSd ? `${f2(dlSd.sim_median)} [${f2(dlSd.sim_lo)}, ${f2(dlSd.sim_hi)}]` : '?'}). Heavy filters above the site’s straight line, i.e. with no loading effect at all: Addis {ad.observed.unbent_site.heavy} (scatter gives {range(adU)}), Delhi {dl.observed.unbent_site.heavy} of {dl.n_heavy} ({range(dlU)}).</li>
          <li><strong>At Addis the scatter has a cause, and it is not loading.</strong> Filters above their curve are dustier and dry-season (Bega), with less OC per PM₂.₅; none of it tracks τ. That is absorption per µg of EC (the MAC by season), so the per-filter correction should stay a function of τ alone.</li>
        </FindingsList>
      </ChartFrame>
    </ExplainOnly>
  )
}

const GROUP_LABEL: Record<Reg['group'], string> = {
  hips: 'HIPS Fabs ÷ a reference (a loading effect makes it negative)', placebo: 'species ÷ PM2.5 (placebo: should be 0)',
  placebo_nv: 'species ÷ PM2.5 without ammonium nitrate and chloride', ec_vs: 'FTIR EC ÷ another species',
}

function Coefficients({ d }: { d: ChecksData }) {
  const specs = [...new Set(d.delhi.regressions.map((r) => r.spec))]
  const [spec, setSpec] = useSearchParam<string>('fc-coef.spec', 'month', specs)
  const color: Record<Reg['group'], string> = { hips: INK.text, placebo: INK.muted, placebo_nv: INK.accent, ec_vs: INK.negative }
  const rows = d.delhi.regressions.filter((r) => r.spec === spec).map((r) => ({
    key: r.ratio, label: r.ratio, color: color[r.group], hollow: r.group === 'placebo', bold: r.group === 'hips',
    values: { b: { v: r.b_V, lo: r.b_V - 1.645 * r.se_V, hi: r.b_V + 1.645 * r.se_V } },
    tip: [r.ratio, `${r.n} filters, ${r.spec_label}`, `b_V ${pm(r.b_V, r.se_V)}${r.group === 'hips' ? ` (IMPROVE curve expects ${f2(r.expected)})` : ''}`, `b_C ${pm(r.b_C, r.se_C)}`],
  }))
  const label = d.delhi.regressions.find((r) => r.spec === spec)?.spec_label ?? spec
  return (
    <ChartFrame id="fc-coef" source={source('Coefficients')} provenance={runLine(d)}
      title="Delhi, species by species" finding="What moves with sampled volume, species by species"
      subtitle={`Each row: log(numerator ÷ reference) = b_V·log(volume) + b_C·log(reference) + ${label}; dots are b_V with 90 % intervals, standard errors clustered by month. FTIR EC and PM₂.₅ exist from March 2024, so the contrast is 12 h against 6 h of sampling in a 9am-to-9am day at 5 L/min. A loading effect in HIPS makes the black rows negative; an offset in PM₂.₅ would push every grey row up alike.`}
      controls={<Segmented label="Comparison" value={spec} options={specs} optionLabel={(s) => d.delhi.regressions.find((r) => r.spec === s)?.spec_label ?? s} onChange={setSpec} />}>
      <Forest rows={rows} labelWidth={250} rowHeight={22} panels={[{ key: 'b', label: 'b_V: change in log ratio per log volume', ref: 0, fmt: f2, domain: [-3.5, 2.5] }]} />
      <Legend items={(Object.keys(GROUP_LABEL) as Reg['group'][]).map((g) => ({ label: GROUP_LABEL[g], color: color[g], shape: g === 'placebo' ? 'ring' as const : undefined }))} />
      <Note summary="The run-length contrast accounts for month.">The run-length contrast with month effects is November 2025: {d.delhi.nov_12h.join(' and ')} (12 h, 1 and 3 November) against nine 6 h filters from 8 November, plus one 8.6 h filter in August. With season + year effects it is the same pair, because every winter filter is 6 h. “Without the two 12 h November filters” shows what is left: every interval widens six- to tenfold. Intervals past ±3.5 are cut at the edge.</Note>
    </ChartFrame>
  )
}

function MassOffset({ d }: { d: ChecksData }) {
  const po = d.delhi.pm_offset, b = po.blanks
  const series: SweepSeries[] = ([['ec', 'FTIR EC ÷ PM2.5', RESEARCH_SERIES[3]], ['oc', 'FTIR OC ÷ PM2.5', RESEARCH_SERIES[0]], ['K', 'K (XRF) ÷ PM2.5', RESEARCH_SERIES[1]]] as const).map(([k, label, color]) => ({
    id: k, label, color, width: 2, marks: false, interval: 'band' as const,
    points: po.c_grid.map((c, i) => {
      const v = po.curves[k].b_V[i], se = po.curves[k].se_V[i]
      return { x: c, y: v, lo: v != null && se != null ? v - 1.645 * se : null, hi: v != null && se != null ? v + 1.645 * se : null, tip: [`c ${fmt(c, 0)} µg`, `${label}: b_V ${v != null && se != null ? pm(v, se) : '?'}`] }
    }),
  }))
  const markers = [
    ...(b ? [{ at: b.median, label: `field blanks, median ${fmt(b.median, 1)} µg` }] : []),
    ...(po.c_star != null ? [{ at: po.c_star, label: `zeroes the placebo, ${fmt(po.c_star, 0)} µg`, color: RESEARCH_SERIES[3] }] : []),
  ]
  return (
    <ChartFrame id="fc-offset" source={source('MassOffset')} provenance={runLine(d)}
      title="A fixed mass on every filter cannot make the placebo"
      subtitle={`If reported PM₂.₅ = true PM₂.₅ + c ÷ volume (a blank or weighing offset of c µg on every filter), the placebo b_V should fall to 0 once c is taken back out. x: c; y: the placebo b_V with that c removed (90 % bands). Public PM₂.₅ is the weighed filter mass ÷ volume with no field blank subtracted, so a blank-sized offset is in the data; Delhi’s ${b?.n ?? '?'} field blanks gained ${b ? `${fmt(b.q25, 1)} to ${fmt(b.q75, 1)} µg (middle half; median ${fmt(b.median, 1)}, network median ${fmt(b.network_median, 1)})` : '(bundle not read)'}. The filters themselves carry ${fmt(po.filter_mass.p5, 0)} to ${fmt(po.filter_mass.p95, 0)} µg.`}>
      <SweepPlot series={series} xLabel="mass offset c on every filter (µg)" yLabel="placebo b_V after removing c" reference={0} xMarkers={markers} height={260}
        background={({ x, ih }) => b ? <rect x={(x as (v: number) => number)(b.q25)} width={Math.max(0, (x as (v: number) => number)(b.q75) - (x as (v: number) => number)(b.q25))} y={0} height={ih} fill={INK.shade} /> : null} />
      {/* the three placebo lines, then what the shading and the guide lines are */}
      <Legend items={[
        ...series.map((s) => ({ label: s.label, color: s.color, shape: 'line' as const, hint: 'line: the placebo b_V with c removed; band: its 90 % interval' })),
        ...(b ? [{ label: 'Delhi field blanks, middle half', color: INK.shade, shape: 'band' as const,
          hint: `${fmt(b.q25, 1)} to ${fmt(b.q75, 1)} µg across ${b.n} field blanks (SPARTAN HIPS network bundle, spartan_Filters.csv)` },
          { label: 'field-blank median', color: INK.text, shape: 'dashed' as const, hint: `${fmt(b.median, 1)} µg` }] : []),
        ...(po.c_star != null ? [{ label: 'c that zeroes the FTIR EC placebo', color: RESEARCH_SERIES[3], shape: 'dashed' as const,
          hint: `${fmt(po.c_star, 1)} µg (90 % ${fmt(po.c_lo, 1)} to ${fmt(po.c_hi, 1)})${b ? `; ${b.n_above_c_star} of ${b.n} field blanks reach it` : ''}` }] : []),
        { label: 'no volume effect (b_V = 0)', color: INK.axis, shape: 'line' as const },
      ]} />
    </ChartFrame>
  )
}

function November({ d }: { d: ChecksData }) {
  const nv = d.delhi.november
  return (
    <ChartFrame id="fc-november" source={source('November')} provenance={runLine(d)} exportable={false}
      title="Delhi, November 2025" finding="The two 12 h filters against the nine 6 h ones"
      subtitle={`The month that carries the run-length contrast. Factor: the 12 h filters’ geometric mean ÷ the 6 h filters’. Exact p: the share of all ${nv.tests[0]?.n_perm ?? 55} ways to pick ${nv.n_12h} of the 11 filters that differ at least as much (the smallest possible p is 1/55 = 0.018). For HIPS, the IMPROVE curve’s expectation from the filters’ own optical depths.`}>
      <div className="closeout-table-scroll" role="region" aria-label="November 2025 comparison" tabIndex={0}>
        <table className="census-table" data-export="text">
          <thead><tr><th>Ratio</th><th>12 h ÷ 6 h</th><th>exact p</th><th>IMPROVE curve expects</th></tr></thead>
          <tbody>{nv.tests.map((t) => <tr key={t.ratio}><td>{t.ratio}</td><td>× {f2(t.factor)}</td><td>{f2(t.p_exact)}</td><td>{t.expected_from_tau != null ? `× ${f2(Math.exp(t.expected_from_tau))}` : ''}</td></tr>)}</tbody>
        </table>
      </div>
      <Note>Semi-volatile share: (nitrate + ammonium + XRF chloride) ÷ PM₂.₅. The 6 h filters carry twice the share and five times the chloride: the PM₂.₅ they weigh is a different aerosol, so species ÷ PM₂.₅ ratios fall on them whatever the run length. Once that part is out of PM₂.₅, FTIR EC ÷ PM₂.₅ differs by under 1 %.</Note>
    </ChartFrame>
  )
}

function DelhiAeth({ d }: { d: ChecksData }) {
  const a = d.delhi.aeth
  const keys = a.fits.map((f) => f.key)
  const [key, setKey] = useSearchParam<string>('fc-aeth.y', 'ec', keys)
  const fit = a.fits.find((f) => f.key === key)!
  const unit: Record<string, string> = { ec: 'FTIR EC (µg/m³)', fabs: 'HIPS Fabs (Mm⁻¹)', pm: 'PM2.5 mass (µg/m³)' }
  const val = (p: AethPt) => (key === 'ec' ? p.ec : key === 'fabs' ? p.fabs : p.pm)
  const points = a.points.map((p) => ({ x: p.bc, y: val(p), color: key === 'fabs' ? INK.accent : RESEARCH_SERIES[3], id: p.id,
    tip: [p.id, p.date, `aethalometer IR BCc ${fmt(p.bc, 2)} µg/m³`, `${unit[key]} ${fmt(val(p), 3)}`, `τ ${fmt(p.tau, 3)}, ${fmt(p.V, 2)} m³`] }))
  const lx = a.points.map((p) => Math.log(p.bc)), ly = a.points.map((p) => Math.log(val(p)))
  const mx = lx.reduce((s, v) => s + v, 0) / lx.length, my = ly.reduce((s, v) => s + v, 0) / ly.length
  const xs = [Math.min(...a.points.map((p) => p.bc)), Math.max(...a.points.map((p) => p.bc))]
  return (
    <ChartFrame id="fc-aeth" source={source('DelhiAeth')} provenance={runLine(d)}
      title="Delhi: FTIR EC follows the aethalometer, HIPS bends"
      subtitle={`x: the Delhi aethalometer’s IR BCc averaged over the filter’s 9am-to-9am day; y: the filter’s value. ${a.n} filters, ${a.first} to ${a.last}, all ${a.hours.join(', ')} h at ${f2(a.volume_range[0])} to ${f2(a.volume_range[1])} m³ (the aethalometer record ends ${a.aeth_last_day}). Line: Deming fit on log scales, slope = the log-log exponent (1 = proportional). ${a.fits.map((f) => `${f.label} ${f2(f.slope)} [${f2(f.lo)}, ${f2(f.hi)}]`).join('; ')}. The IMPROVE curve expects ${f2(a.expected_hips_slope)} for HIPS at these optical depths. With one run length it tests linearity in loading (${a.ec_on_filter[0]} to ${a.ec_on_filter[1]} µg of EC on the filter), not run length.`}
      controls={<Segmented label="y" value={key} options={keys} optionLabel={(k) => a.fits.find((f) => f.key === k)?.label ?? k} onChange={setKey} />}>
      <Scatter points={points} xLabel="aethalometer IR BCc, same 9am day (µg/m³)" yLabel={unit[key]} xLog yLog maxSide={400}
        over={({ x, y }) => <line x1={x(xs[0])} x2={x(xs[1])} y1={y(Math.exp(my + fit.slope * (Math.log(xs[0]) - mx)))} y2={y(Math.exp(my + fit.slope * (Math.log(xs[1]) - mx)))} stroke={INK.fit} strokeWidth={1.5} pointerEvents="none" />} />
    </ChartFrame>
  )
}

/** a histogram's x range: from its first bar's left edge to its last bar's right edge */
const xDom = (series: SweepSeries[]): [number, number] | undefined => {
  const pts = series.flatMap((x) => x.points)
  return pts.length ? [Math.min(...pts.map((p) => p.x0 ?? (p.x as number))), Math.max(...pts.map((p) => p.x1 ?? (p.x as number)))] : undefined
}

const VIEW_SHORT: Record<string, string> = { measured: 'as measured, 1:1 at MAC 10', linearised: 'linearised, 1:1 at MAC 10', curve: 'IMPROVE curve', unbent_site: 'site’s straight line' }

function AboveCounts({ d }: { d: ChecksData }) {
  const sites = d.above.sites.map((s) => s.site)
  const [site, setSite] = useSearchParam<string>('fc-above.site', sites[0], sites)
  const views = d.above.views.map((v) => v.key)
  const [view, setView] = useSearchParam<string>('fc-above.view', 'unbent_site', views)
  const [subset, setSubset] = useSearchParam<'all' | 'heavy'>('fc-above.sub', 'heavy', ['all', 'heavy'])
  const [truth, setTruth] = useSearchParam<'site' | 'improve'>('fc-above.truth', 'site', ['site', 'improve'])
  const s = sim(d, site, view, subset, truth)
  const st = d.above.sites.find((x) => x.site === site)!
  const series: SweepSeries[] = useMemo(() => {
    if (!s?.hist) return []
    const nz = s.hist.flatMap((c, i) => (c ? [i] : []))
    const lo = Math.max(0, Math.min(nz[0], s.observed) - 1), hi = Math.min(s.hist.length - 1, Math.max(nz[nz.length - 1], s.observed) + 1)
    const counts = s.hist.slice(lo, hi + 1), edges = Array.from({ length: counts.length + 1 }, (_, i) => lo + i - 0.5)
    return [histogramSeries({ id: 'sim', label: 'simulated draws', color: INK.accent, fill: 0.6, bars: true, edges, counts, total: d.settings.n_sim,
      tip: (i, v) => [`${lo + i} filters above`, `${fmt(100 * v, 1)} % of ${d.settings.n_sim} draws`] })]
  }, [s, d.settings.n_sim])
  const viewLabel = d.above.views.find((v) => v.key === view)?.label ?? view
  const table = d.above.sims.filter((x) => x.site === site && x.truth === truth && x.ec_error === 'phoenix' && x.view !== 'resid_sd')
  return (
    <ChartFrame id="fc-above" source={source('AboveCounts')} provenance={runLine(d)}
      title="Filters above the line" finding="Observed against measurement error and real spread alone"
      subtitle={`${site}, ${st.n} filters with FTIR EC (${st.n_heavy} heavy, τ ≥ ${d.settings.heavy_tau}). Above = HIPS reads more than the line for that filter’s FTIR EC (with FTIR EC on the y axis these sit below the 1:1). Bars: the share of ${d.settings.n_sim} simulated draws with that many filters above ${viewLabel}; red line: the observed count. Each draw takes the IMPROVE curve as the truth (${truth === 'site' ? `at ${site}’s own absorption per µg of EC, a ${fmt(st.a_site, 4)} /µg = ${f2(st.a_ratio)}× IMPROVE` : `at IMPROVE’s level, a ${fmt(d.settings.a_per_ug, 4)} /µg`}), multiplies each filter’s absorption per EC by a log-normal real spread of ${fmt(100 * d.settings.real_spread, 0)} %, and adds ${fmt(100 * d.settings.fabs_error, 1)} % Fabs and ${fmt(100 * d.settings.ec_error, 1)} % EC reading error (Phoenix collocated pair). Seed ${d.settings.seed}.`}
      controls={<>
        <Segmented label="Site" value={site} options={sites} onChange={setSite} />
        <Segmented label="Line" value={view} options={views} optionLabel={(v) => VIEW_SHORT[v] ?? v} onChange={setView} />
        <Segmented label="Filters" value={subset} options={['all', 'heavy'] as const} optionLabel={(v) => (v === 'heavy' ? `heavy (τ ≥ ${d.settings.heavy_tau})` : 'all')} onChange={setSubset} />
        <Segmented label="Truth" value={truth} options={['site', 'improve'] as const} optionLabel={(v) => (v === 'site' ? 'site’s own level' : 'IMPROVE level')} onChange={setTruth} />
      </>}>
      {s && <SweepPlot series={series} xLabel={`filters above ${VIEW_SHORT[view] ?? view}`} yLabel="share of simulated draws" height={220}
        xDomain={xDom(series)} xFormat={(v) => (Number.isInteger(+v) ? String(v) : '')}
        xMarkers={[{ at: s.observed, label: `observed ${s.observed}`, color: INK.negative }]} />}
      <div className="closeout-table-scroll" role="region" aria-label="Observed and simulated counts" tabIndex={0}>
        <table className="census-table" data-export="text">
          <thead><tr><th>Line</th><th>Filters</th><th>Observed</th><th>Simulated median [90 %]</th><th>Share of draws with as many or more</th></tr></thead>
          <tbody>{table.map((x) => <tr key={`${x.view}${x.subset}`} style={x.view === view && x.subset === subset ? { fontWeight: 600 } : undefined}>
            <td>{VIEW_SHORT[x.view] ?? x.view}</td><td>{x.subset}</td><td>{x.observed}</td><td>{range(x)}</td><td>{f2(x.p_at_least)}</td></tr>)}</tbody>
        </table>
      </div>
    </ChartFrame>
  )
}

function WhatDiffers({ d }: { d: ChecksData }) {
  const nums = d.above.distinguishing.filter((x) => x.kind === 'num')
  const keys = [...new Set(nums.map((x) => x.key))]
  const sites = d.above.sites.map((s) => s.site)
  const rows = keys.map((k) => {
    const label = nums.find((x) => x.key === k)!.label
    const values: Record<string, { v: number }> = {}
    const tips: string[] = [label]
    for (const s of sites) {
      const x = nums.find((q) => q.key === k && q.site === s)
      if (x?.rho != null) { values[s] = { v: x.rho }; tips.push(`${s}: ρ ${f2(x.rho)}, p ${fmt(x.p, 2)}, median ${fmt(x.median_above, 3)} above against ${fmt(x.median_below, 3)} below`) }
    }
    const mech = nums.find((x) => x.key === k)?.mechanical
    return { key: k, label: mech ? `${label} *` : label, color: mech ? INK.muted : INK.text, hollow: mech, values, tip: tips }
  })
  const cats = d.above.distinguishing.filter((x) => x.kind === 'cat')
  return (
    <ChartFrame id="fc-differ" source={source('WhatDiffers')} provenance={runLine(d)}
      title="What the filters above their curve have in common"
      subtitle="Residual = log τ − log of the site’s own curve (IMPROVE bend at τ∞ 2.26, the site’s absorption per µg of EC); above = residual over 0. Dots: Spearman rank correlation ρ of the residual with each property, per site (positive = more of it on filters above the curve). * marks properties that contain FTIR EC or τ themselves, which an EC reading error alone correlates with the residual.">
      <Forest rows={rows} labelWidth={200} panels={sites.map((s) => ({ key: s, label: `${s}: ρ with the residual`, ref: 0, fmt: f2, domain: [-0.7, 0.7] as [number, number] }))} />
      <div className="closeout-table-scroll" role="region" aria-label="Share above by season and lot" tabIndex={0}>
        <table className="census-table" data-export="text">
          <thead><tr><th>Site</th><th>Grouping</th><th>Share of filters above their curve</th><th>χ² p</th></tr></thead>
          <tbody>{cats.map((x) => <tr key={`${x.site}${x.key}`}><td><SiteDot site={x.site} />{x.site}</td><td>{x.label}</td>
            <td>{x.groups!.map((g) => `${g.level} ${fmt(100 * g.share_above, 0)} % (${g.n})`).join(' · ')}</td><td>{fmt(x.p, 2)}</td></tr>)}</tbody>
        </table>
      </div>
      <Note summary="Compare the season and site of filters on each side of the curve.">Addis: filters above their curve are dry-season (Bega) and dusty (Si, Al, Fe and Ca per PM₂.₅), with less OC per PM₂.₅; lot 248 is the first dry season (December 2022 to March 2023), so lot and season cannot be separated. Nothing tracks τ, so the heavy filters are not escaping the bend: they absorb more per µg of EC. Delhi: weak (dust ratios ρ 0.2 to 0.27; season p {fmt(cats.find((x) => x.site === 'Delhi' && x.key === 'season')?.p, 2)}). For a per-filter correction this means the factor should depend on τ alone; the remaining spread is a question for the MAC by season.</Note>
    </ChartFrame>
  )
}
