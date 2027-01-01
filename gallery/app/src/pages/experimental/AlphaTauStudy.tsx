import { useMemo } from 'react'
import { ChartFrame, ExplainOnly, Note, Segmented, Toggle } from '@/components/ChartFrame'
import { FindingsList } from '@/components/Findings'
import { Key } from '@/components/Key'
import { ScrubField } from '@/components/ScrubField'
import { Marker } from '@/components/RefLines'
import { Def, Defs, Eq, Tex } from '@/components/Tex'
import { HipsFormulaGraph } from '@/components/HipsFormulaGraph'
import { ScatterPlot, type ScatterPoint, type ScatterScales } from '@/components/ScatterPlot'
import { SweepPlot, type SweepSeries } from '@/components/SweepPlot'
import { f2, fmt, pct, signed } from '@/lib/format'
import { curveGraph, hipsResponse as curveAt } from '@/lib/hipsEquations'
import { CENTRAL_CEILING } from '@/lib/hipsLinearise'
import { IMPROVE_HOLES, inverse, pixelationLimit, twoZone } from '@/lib/hipsPattern'
import { RESEARCH_SERIES } from '@/lib/palettes'
import { INK } from '@/lib/theme'
import { useSearchParam } from '@/lib/url'
import { Forest, sourceOf, useXp, type XpBase } from './shared'

/**
 * Warren's alpha and our ceiling (30 Nov 2026): White et al. (2025) Eq. 15 beside our curve τ = L/(1 + L/τ∞), which α
 * mimics which τ∞, both against IMPROVE and CSN, what each does to Addis and Delhi; and whether IMPROVE's dark filters are
 * fire smoke. gallery/data/export_hips_alpha_tau.py; research/improve_hips_offset/hips_alpha_tau_fire_20261130.ipynb;
 * docs/notes/hips-alpha-tau-2026-11-30.md. Model functions from lib/hipsPattern.ts.
 */

type Inf = number | 'inf' | null
interface MapRow { tau_inf: number; variance_alpha: number | null; full_alpha: Inf; full_rms: number | null; full_top: number; addis_alpha: Inf; addis_rms: number | null; addis_top: number }
interface InvRow { alpha: Inf; variance: number; full_tau_inf: Inf; full_rms: number | null; full_top: number; addis_tau_inf: Inf; addis_rms: number | null; addis_top: number }
interface Family { best: Inf; scale: number; rms_log: number; aic: number; grid: Inf[]; profile: number[]; scales: number[] }
interface Dataset { key: string; label: string; x_label: string; scale_start: number; groups: { x: number; tau: number; n: number }[]; curve: Family; screen: Family }
interface Applied { key: string; label: string; kind: 'none' | 'curve' | 'screen'; value: Inf; factor_addis: number; factor_delhi: number; factor_cut: number; n: number; past: number
  slope: number; intercept: number; mac: number; matched: { value: Inf; rms: number } | null }
interface Share { key?: string; label?: string; n: number; past_cut: number; past_limit: number; n_cut: number; n_limit: number }
interface ByRows<K extends string> { key: string; rows: (Share & Record<K, number>)[] }
interface SmokeRow { pop: string; band: string; n: number; ocec_median: number; organic: number; westfire: number; wildfire: number }
interface Refit { key: string; label: string; filters: number; sites: number; groups: number; tau_inf: number; lo: number; hi: Inf; fabs_per_ec: number; a: number; rms_log: number
  darkest_tau: number; darkest_loading: number; medians: [number, number, number][] }
interface AlphaTau extends XpBase {
  settings: { h: number; limit_tau: number; cut: number; area_cm2: number; a_per_ug: number; ocec_smoke: number; fire_months: number[]; west: string[]; urban: string[]; city: string[]; fit_from: number; n_boot: number }
  mapping: { ranges: { key: string; label: string; lo: number; hi: number }[]; variance_limit_tau_inf: number; rows: MapRow[]; inverse: InvRow[] }
  datasets: Dataset[]
  applied: { addis_median_tau: number; addis_n: number; delhi_median_tau: number; delhi_n: number; mac: number; lambda: number; rows: Applied[] }
  shares: { meeting: Share[]; all: Share[]; month: ByRows<'month'>[]; year: ByRows<'year'>[]; season: { key: string; rows: (Share & { season: string })[] }[]
    rural_region: (Share & { region: string; season: string })[]; top_sites_past_limit: { site: string; cls: string; n: number; of: number }[] }
  smoke: SmokeRow[]
  refits: Refit[]
}

const source = sourceOf('AlphaTauStudy')
const runLine = (d: AlphaTau) => `export_hips_alpha_tau.py · ${d.generated.slice(0, 10)} · hips_alpha_tau_fire_20261130.ipynb`
const num = (v: Inf): number => (v === 'inf' ? Infinity : v == null ? NaN : v)
const infText = (v: Inf, digits = 2) => (v === 'inf' ? '∞' : fmt(v, digits))
const SIDE = 380
const POP_LABEL: Record<string, string> = { meeting_rural: 'Rural as in the meeting', rural: 'Rural sites', city: 'Other city sites', urban: 'Six urban sites' }
const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']

// ------------------------------------------------------------------ the two families (lib/hipsPattern for White's)
/** White's screen; alpha = ∞ is the fully pixelated deposit */
const screenAt = (x: number, alpha: number) => (Number.isFinite(alpha) ? twoZone(x, alpha) : -Math.log(IMPROVE_HOLES * Math.exp(-x / IMPROVE_HOLES) + 1 - IMPROVE_HOLES))
/** the scale a in model(a x) that fits the medians best (golden section on log a), and the RMS of the log residuals */
function fitScale(xs: number[], ts: number[], model: (x: number) => number, a0: number): { a: number; rms: number } {
  const rms = (la: number) => { const a = Math.exp(la); let s = 0; for (let i = 0; i < xs.length; i++) { const d = Math.log(Math.max(model(a * xs[i]), 1e-12)) - Math.log(ts[i]); s += d * d } return Math.sqrt(s / xs.length) }
  let lo = Math.log(a0 / 4), hi = Math.log(a0 * 4)
  const g = (Math.sqrt(5) - 1) / 2
  let c = hi - g * (hi - lo), d = lo + g * (hi - lo), fc = rms(c), fd = rms(d)
  for (let i = 0; i < 60; i++) {
    if (fc < fd) { hi = d; d = c; fd = fc; c = hi - g * (hi - lo); fc = rms(c) } else { lo = c; c = d; fc = fd; d = lo + g * (hi - lo); fd = rms(d) }
  }
  const la = (lo + hi) / 2
  return { a: Math.exp(la), rms: rms(la) }
}
/** the best-matching α for a τ∞ over τ 0 to 1.5, interpolated on log scales in the exported mapping */
function matchedAlpha(rows: MapRow[], ceiling: number): number {
  const ok = rows.filter((r) => typeof r.full_alpha === 'number')
  if (ceiling <= ok[0].tau_inf) return num(ok[0].full_alpha)
  for (let i = 1; i < ok.length; i++) if (ceiling <= ok[i].tau_inf) {
    const t0 = Math.log(ok[i - 1].tau_inf), t1 = Math.log(ok[i].tau_inf), u = (Math.log(ceiling) - t0) / (t1 - t0)
    return Math.exp(Math.log(num(ok[i - 1].full_alpha)) * (1 - u) + Math.log(num(ok[i].full_alpha)) * u)
  }
  return num(ok[ok.length - 1].full_alpha)
}
const pathOf = (pts: [number, number][]) => pts.filter(([a, b]) => Number.isFinite(a) && Number.isFinite(b)).map(([a, b], i) => `${i ? 'L' : 'M'}${a.toFixed(1)},${b.toFixed(1)}`).join('')
const range = (a: number, b: number, step: number) => Array.from({ length: Math.round((b - a) / step) + 1 }, (_, i) => a + i * step)
// where a value sits in its range on a log scale (0 to 1), for the scrub field's tinted bar
const logFill = (v: number, lo: number, hi: number) => Math.log(v / lo) / Math.log(hi / lo)
const T_RANGE: [number, number] = [1, 12], A_RANGE: [number, number] = [1, 300]

export function AlphaTauStudy() {
  const { data, state } = useXp<AlphaTau>('hips_alpha_tau', 'Warren’s alpha and our ceiling')
  if (!data) return <>{state}</>
  return <>
    <Findings d={data} />
    <Equations d={data} />
    <Mapping d={data} />
    <Families d={data} />
    <Consequences d={data} />
    <SharesChart d={data} />
    <SmokeTable d={data} />
    <SmokeCeiling d={data} />
  </>
}

// ------------------------------------------------------------------ short answers
function Findings({ d }: { d: AlphaTau }) {
  const row = (t: number) => d.mapping.rows.find((r) => Math.abs(r.tau_inf - t) < 1e-6)
  const inv = (a: number | 'inf') => d.mapping.inverse.find((r) => r.alpha === a)
  const ap = (k: string) => d.applied.rows.find((r) => r.key === k)!
  const sh = (k: string, set: 'meeting' | 'all' = 'meeting') => d.shares[set].find((s) => s.key === k)!
  const sm = (pop: string, band: string) => d.smoke.find((s) => s.pop === pop && s.band === band)!
  const rf = (k: string) => d.refits.find((r) => r.key === k)!
  const ds = (k: string) => d.datasets.find((s) => s.key === k)!
  const pub = row(2.26), r326 = row(3.26), a10 = inv(10), a3 = inv(3), ainf = inv('inf')
  const mr = sh('meeting_rural'), ur = sh('urban'), city = sh('city'), rural = sh('rural')
  const ruralSeason = d.shares.season.find((s) => s.key === 'meeting_rural')!.rows
  const rest = ds('rest')
  return (
    <ExplainOnly>
      <ChartFrame id="xat-findings" title="Warren’s alpha and our ceiling: short answers" exportable={false}>
        <FindingsList note={<>{runLine(d)}. Ann’s questions of 24 Nov: put White’s equation beside ours, and are IMPROVE’s dark filters wildfire smoke?</>}>
          <li><strong>The two only agree where the bend is mild.</strong> α 10 behaves like τ∞ {infText(a10?.full_tau_inf ?? null)} (correction factors within {pct(a10?.full_rms, 1)} over τ 0 to 1.5), α 3 like {infText(a3?.full_tau_inf ?? null, 1)}; our published 2.26 needs α {infText(pub?.full_alpha ?? null, 0)} ({pct(pub?.full_rms, 0)} apart), close to the α 14.6 the CSN pairs give; November to June’s 3.26 is α {infText(r326?.full_alpha ?? null, 1)}. They agree within 5 % only from τ∞ about 3 (α 10 or less) and within 10 % from about 2.2; below τ∞ about 1.5 no α on IMPROVE’s screen comes within 25 %, and a fully pixelated screen acts like τ∞ {infText(ainf?.full_tau_inf ?? null, 1)} until it stops at τ {fmt(d.settings.limit_tau, 3)}.</li>
          <li><strong>The data barely choose.</strong> IMPROVE November to June: curve τ∞ {infText(rest.curve.best)} misses by {pct(rest.curve.rms_log, 1)}, the best screen (α {infText(rest.screen.best, 1)}) by {pct(rest.screen.rms_log, 1)}. All months: the fully pixelated screen fits a little better than any curve. CSN cannot tell them apart.</li>
          <li><strong>At Addis (median τ {fmt(d.applied.addis_median_tau, 2)}) the factor runs from × {f2(ap('s3').factor_addis)} (α 3) through × {f2(ap('s10').factor_addis)} (α 10) and × {f2(ap('c_rest').factor_addis)} (τ∞ 3.26) to × {f2(ap('c_pub').factor_addis)} (τ∞ 2.26)</strong>; at Delhi (median τ {fmt(d.applied.delhi_median_tau, 2)}) from × {f2(ap('s3').factor_delhi)} to × {f2(ap('c_pub').factor_delhi)}. The MAC for slope 1 at Addis follows: {fmt(ap('s3').mac, 1)}, {fmt(ap('s10').mac, 1)}, {fmt(ap('c_rest').mac, 1)}, {fmt(ap('c_pub').mac, 1)}. There is no single Addis MAC.</li>
          <li><strong>The meeting’s shares are right, but “rural” is not all rural.</strong> Rural {pct(mr.past_cut, 1)} past τ {d.settings.cut} and {pct(mr.past_limit, 2)} past {fmt(d.settings.limit_tau, 3)} ({mr.n.toLocaleString()} filters); urban {pct(ur.past_cut, 1)} and {pct(ur.past_limit, 1)}. Of the {mr.n_limit.toLocaleString()} rural filters past {fmt(d.settings.limit_tau, 3)}, {city.n_limit.toLocaleString()} are from nine other city sites (New York, Nogales, Washington…, OC/EC about 2). At the remaining rural sites {pct(rural.past_limit, 2)} are past it.</li>
          <li><strong>The 7 % are mostly not wildfire.</strong> {pct(ruralSeason[0].n_cut / (ruralSeason[0].n_cut + ruralSeason[1].n_cut), 0)} of the rural filters past τ {d.settings.cut} are from November to June, most in the eastern US, and {pct(sm('meeting_rural', 'past_cut').wildfire, 0)} carry the smoke flag (the base rate is {pct(sm('meeting_rural', 'all').wildfire, 0)}). <strong>The darkest rural ones partly are:</strong> past {fmt(d.settings.limit_tau, 3)} at rural sites, {pct(sm('rural', 'past_limit').westfire, 0)} are western July to October and {pct(sm('rural', 'past_limit').wildfire, 0)} are smoke-flagged, peaking in August and in 2017, 2018 and 2020. Urban dark filters peak in winter.</li>
          <li><strong>Removing smoke gives the same ceiling as removing the months.</strong> All months without smoke-flagged filters τ∞ {f2(rf('no_wildfire').tau_inf)} [{f2(rf('no_wildfire').lo)}, {infText(rf('no_wildfire').hi)}], November to June {f2(rf('rest').tau_inf)} [{f2(rf('rest').lo)}, {infText(rf('rest').hi)}]; smoke-flagged filters alone {f2(rf('wildfire_only').tau_inf)}. At the same TOR loading the smoke filters read less HIPS per EC, so the fire-season bend is composition, not just more loading. Whether HIPS or TOR’s EC reads smoke differently, these data cannot say.</li>
        </FindingsList>
      </ChartFrame>
    </ExplainOnly>
  )
}

// ------------------------------------------------------------------ the equations
const T = String.raw

function Equations({ d }: { d: AlphaTau }) {
  const h = IMPROVE_HOLES
  const sigma = d.settings.a_per_ug * 100 * d.settings.area_cm2 // m²/g on light filters: a = σ / (100 A)
  const graph = useMemo(() => curveGraph({ a_per_ug: d.settings.a_per_ug, area: d.settings.area_cm2, ceiling: CENTRAL_CEILING }), [d.settings.a_per_ug, d.settings.area_cm2])
  return (
    <ChartFrame id="xat-equations" source={source('Equations')} exportable={false}
      title="How screen contrast and the HIPS ceiling change optical depth"
      subtitle="Start with TOR EC on a filter. Compare the optical depth each model predicts for the same deposit mass. Derivation gives both models side by side and explains when their early bends match.">
      <HipsFormulaGraph dag={graph} label="The forward HIPS curve under both deposit models" reference={<>
        <div className="math-columns">
          <div>
            <strong>Ours (the gallery’s curve)</strong>
            <Eq n={1} label="tau equals x over one plus x over tau infinity">{T`\tau = \frac{x}{1 + x/\tau_\infty}`}</Eq>
            <Eq n={2} label="x equals a times L">{T`x = a\,L`}</Eq>
            <Defs>
              <Def sym={T`\tau`}>the optical depth HIPS reports, <Tex>{T`F_\mathrm{abs}\,V/(100\,A)`}</Tex>, with <Tex>V</Tex> the sampled volume and <Tex>A</Tex> the deposit area.</Def>
              <Def sym="L">TOR EC on the filter, µg.</Def>
              <Def sym="a">absorption per µg of EC on light filters, {d.settings.a_per_ug} µg<sup>−1</sup> ({fmt(sigma, 1)} m²/g on a {d.settings.area_cm2} cm² deposit).</Def>
              <Def sym="x">the optical depth if every µg of EC were read the same way (an evenly spread deposit).</Def>
              <Def sym={T`\tau_\infty`}>our ceiling: the optical depth the curve approaches and never reaches. Smaller <Tex>{T`\tau_\infty`}</Tex>, stronger loading effect.</Def>
            </Defs>
            <p className="math-aside">Deposit: clumps scattered at random (a Poisson number of clumps of random thickness), thickness variance <Tex>{T`\sigma^2 = 2/\tau_\infty`}</Tex>.</p>
          </div>
          <div>
            <strong>White et al. (2025), Eq. 15</strong>
            <Eq n={3} label="tau equals minus the natural log of h e to the minus alpha x over omega plus one minus h times e to the minus x over omega">
              {T`\tau = -\ln\!\left[h\,e^{-\alpha x/\omega} + (1-h)\,e^{-x/\omega}\right]`}
            </Eq>
            <Eq n={4} label="omega equals one plus alpha minus one times h">{T`\omega = 1 + (\alpha - 1)\,h`}</Eq>
            <Defs>
              <Def sym="x">the same <Tex>{T`x = a\,L`}</Tex> as in ours: the optical depth of an evenly spread deposit.</Def>
              <Def sym="h">the share of the filter over the support screen’s holes, {h} on IMPROVE’s screen.</Def>
              <Def sym={T`\alpha`}>White’s screen contrast: how many times thicker the deposit is over the holes than between them. <Tex>{T`\alpha = 1`}</Tex> is an even deposit.</Def>
              <Def sym={T`\omega`}>keeps the mean thickness at 1, so both curves start with slope 1.</Def>
            </Defs>
            <p className="math-aside">As <Tex>{T`\alpha \to \infty`}</Tex> (fully pixelated), <Tex>{T`\tau`}</Tex> cannot pass <Tex>{T`-\ln(1-h) = ${fmt(pixelationLimit(), 3)}`}</Tex>, the pixelation limit.
              Thickness variance <Tex>{T`\sigma^2 = h(1-h)(\alpha-1)^2/\omega^2`}</Tex>, at most <Tex>{T`(1-h)/h = ${fmt((1 - h) / h, 2)}`}</Tex>.</p>
          </div>
        </div>
        <div className="math-compare">
          <strong>How they compare</strong>
          <Eq n={5} label="the correction factor equals x over tau">{T`c = \frac{x}{\tau}`}</Eq>
          <Eq n={6} label="near zero, tau is about x minus sigma squared x squared over two" when={<>as <Tex>{T`\tau \to 0`}</Tex></>}>{T`\tau \approx x - \frac{\sigma^2 x^2}{2}`}</Eq>
          <p className="math-aside"><Tex>c</Tex> is the correction factor on a filter (<Tex>{T`1/(1 - \tau/\tau_\infty)`}</Tex> in ours): how much more absorption there is than HIPS reports. At zero depth the limiting factor is 1. Each curve’s early bend depends on its own thickness variance <Tex>{T`\sigma^2`}</Tex>, so the early bend compares directly. The same early bend is possible only for <Tex>{T`\tau_\infty \ge ${fmt(d.mapping.variance_limit_tau_inf, 2)}`}</Tex>, with equality only in the fully pixelated limit. The largest possible variance on IMPROVE’s screen is <Tex>{T`(1-h)/h`}</Tex>. Model code: <code>lib/hipsPattern.ts</code>.</p>
        </div>
      </>} />
    </ChartFrame>
  )
}

// ------------------------------------------------------------------ τ∞ ↔ α
function CurveInspection({ d, ceiling = CENTRAL_CEILING, alpha }: { d: AlphaTau; ceiling?: number; alpha?: number }) {
  const dag = useMemo(() => curveGraph({ a_per_ug: d.settings.a_per_ug, area: d.settings.area_cm2, ceiling, alpha }), [d, ceiling, alpha])
  return <>
    <p className="eq-hint">Worked example with the IMPROVE light-filter coefficient. Both curves use the same EC mass and scale here. The data comparison fits each scale separately.</p>
    <HipsFormulaGraph dag={dag} label="Two HIPS models for one EC loading" />
  </>
}

function Mapping({ d }: { d: AlphaTau }) {
  const [view, setView] = useSearchParam<'alpha' | 'misfit'>('xat.map', 'alpha', ['alpha', 'misfit'])
  const rows = d.mapping.rows
  const colors = [RESEARCH_SERIES[0], RESEARCH_SERIES[1]]
  const series: SweepSeries[] = d.mapping.ranges.map((g, i) => ({
    id: g.key, label: `matched over ${g.label}`, color: colors[i], width: 2, marks: false,
    points: rows.flatMap((r) => {
      const a = r[`${g.key}_alpha` as 'full_alpha'], m = r[`${g.key}_rms` as 'full_rms']
      const y = view === 'alpha' ? num(a) : m == null ? NaN : 100 * m
      return Number.isFinite(y) && y > 0 && (view === 'misfit' || y <= 400) ? [{ x: r.tau_inf, y, tip: [`τ∞ ${fmt(r.tau_inf, 2)}`, `best α ${infText(a, 1)}`, `misfit ${pct(m, 1)} (τ to ${fmt(r[`${g.key}_top` as 'full_top'], 2)})`] }] : []
    }),
  }))
  if (view === 'alpha') series.push({ id: 'var', label: 'same early bend (thickness variance)', color: INK.muted, dash: '4 3', marks: false,
    points: rows.flatMap((r) => r.variance_alpha != null && r.variance_alpha < 400 ? [{ x: r.tau_inf, y: r.variance_alpha, tip: [`τ∞ ${fmt(r.tau_inf, 2)}`, `α ${fmt(r.variance_alpha, 1)} has the same thickness variance`] }] : []) })
  const markers = [{ at: 2.26, label: 'published 2.26' }, { at: 3.26, label: 'Nov–Jun 3.26' }]
  return (
    <ChartFrame id="xat-map" equations={<CurveInspection d={d} />} source={source('Mapping')} provenance={runLine(d)}
      title="Which α mimics a given τ∞" finding="Within 5 % from τ∞ about 3, and below about 1.5 none comes within 25 %"
      subtitle={`For each ceiling τ∞, the screen contrast α (IMPROVE’s screen, h ${IMPROVE_HOLES}) whose correction factor is closest to the curve’s, as the RMS of the log ratio over a grid of τ (about a relative difference): over τ 0 to 1.5, and over the Addis range 0.5 to 1.6. A curve is matched up to 0.9 τ∞, where its factor still has an answer. Dashed: the α with the same early bend, which exists only from τ∞ ${fmt(d.mapping.variance_limit_tau_inf, 2)}.`}
      controls={<Segmented label="Show" value={view} options={['alpha', 'misfit'] as const} optionLabel={(v) => (v === 'alpha' ? 'Best α' : 'Misfit')} onChange={setView} />}>
      <SweepPlot series={series} xScale="log" yScale="log" xLabel="our ceiling τ∞" yLabel={view === 'alpha' ? 'best-matching α' : 'misfit of the correction factor (%)'}
        yDomain={view === 'alpha' ? [1, 400] : [0.05, 150]} xMarkers={markers} yMarkers={view === 'misfit' ? [{ at: 5, label: '5 %' }] : []} height={280} />
      <Key items={series.map((s) => ({ label: s.label, color: s.color, kind: s.dash ? 'dash' as const : 'line' as const }))} />
      <div className="closeout-table-scroll" role="region" aria-label="The τ∞ equivalent of each α" tabIndex={0}>
        <table className="census-table" data-export="text">
          <thead><tr><th>White’s α</th><th>Thickness variance</th><th>Equivalent τ∞, τ 0 to 1.5</th><th>Misfit</th><th>Equivalent τ∞, Addis range</th><th>Misfit</th></tr></thead>
          <tbody>{d.mapping.inverse.map((r) => (
            <tr key={String(r.alpha)}>
              <td>{r.alpha === 'inf' ? '∞ (fully pixelated)' : r.alpha === 3 ? '3 (a less patterned deposit)' : fmt(r.alpha, r.alpha === 14.6 ? 1 : 0)}</td>
              <td>{fmt(r.variance, 2)}</td>
              <td>{r.full_tau_inf === 'inf' ? 'no ceiling' : fmt(r.full_tau_inf, 2)}{r.full_top < 1.5 ? ` (τ < ${fmt(r.full_top, 2)})` : ''}</td><td>{pct(r.full_rms, 1)}</td>
              <td>{r.addis_tau_inf === 'inf' ? 'no ceiling' : fmt(r.addis_tau_inf, 2)}{r.addis_top < 1.6 ? ` (τ < ${fmt(r.addis_top, 2)})` : ''}</td><td>{pct(r.addis_rms, 1)}</td>
            </tr>))}</tbody>
        </table>
      </div>
      <Note summary="Compare corrections at the same optical depth.">Read across: α 10 and τ∞ about 2.9 correct a filter within 5 % of each other anywhere below τ 1.5; α 3 and τ∞ about 9 within 0.5 %. A fully pixelated screen has no answer past τ {fmt(d.settings.limit_tau, 3)}, so it is matched below that only.</Note>
    </ChartFrame>
  )
}

// ------------------------------------------------------------------ both families on the data, with sliders
function Families({ d }: { d: AlphaTau }) {
  const keys = d.datasets.map((s) => s.key)
  const [setKey, setSet] = useSearchParam<string>('xat.set', 'rest', keys)
  const [tRaw, setT] = useSearchParam<string>('xat.t', '2.26')
  const [aRaw, setA] = useSearchParam<string>('xat.a', '10')
  const [linkRaw, setLink] = useSearchParam<string>('xat.link', '0', ['0', '1'])
  const link = linkRaw === '1'
  const ceiling = Math.min(T_RANGE[1], Math.max(T_RANGE[0], +tRaw || 2.26))
  const alpha = link ? matchedAlpha(d.mapping.rows, ceiling) : Math.min(A_RANGE[1], Math.max(A_RANGE[0], +aRaw || 10))
  const ds = d.datasets.find((s) => s.key === setKey) ?? d.datasets[0]
  const xs = ds.groups.map((g) => g.x), ts = ds.groups.map((g) => g.tau)
  const fitC = useMemo(() => fitScale(xs, ts, (x) => curveAt(x, ceiling), ds.scale_start), [ds, ceiling]) // eslint-disable-line react-hooks/exhaustive-deps
  const fitS = useMemo(() => fitScale(xs, ts, (x) => screenAt(x, alpha), ds.scale_start), [ds, alpha]) // eslint-disable-line react-hooks/exhaustive-deps
  const invS = useMemo(() => inverse((x) => screenAt(x, alpha)), [alpha])
  const cCurve = RESEARCH_SERIES[0], cScreen = RESEARCH_SERIES[3]
  const xmax = Math.max(...xs) * 1.1, tmax = Math.max(...ts) * 1.25
  const points: ScatterPoint[] = ds.groups.map((g, i) => ({ key: `${ds.key}/${i}`, x: g.x, y: g.tau, color: INK.text, r: 4,
    tip: [ds.label, `group median ${fmt(g.x, ds.key === 'csn' ? 3 : 1)}, τ ${fmt(g.tau, 3)}`, `${g.n.toLocaleString()} filters`,
      `curve (τ∞ ${f2(ceiling)}): ${signed(100 * (g.tau / curveAt(fitC.a * g.x, ceiling) - 1), 1)} %`, `screen (α ${fmt(alpha, 1)}): ${signed(100 * (g.tau / screenAt(fitS.a * g.x, alpha) - 1), 1)} %`] }))
  const lines = ({ x, y, iw, ih }: ScatterScales) => {
    const grid = range(0, xmax, xmax / 160)
    return <g pointerEvents="none">
      <clipPath id="xat-fam-clip"><rect width={iw} height={ih} /></clipPath>
      <g clipPath="url(#xat-fam-clip)">
        <path d={pathOf(grid.map((v) => [x(v), y(fitC.a * v)]))} fill="none" stroke={INK.muted} strokeDasharray="2 3" strokeWidth={1} />
        <path d={pathOf(grid.map((v) => [x(v), y(curveAt(fitC.a * v, ceiling))]))} fill="none" stroke={cCurve} strokeWidth={2.5} />
        <path d={pathOf(grid.map((v) => [x(v), y(screenAt(fitS.a * v, alpha))]))} fill="none" stroke={cScreen} strokeWidth={2.5} strokeDasharray="7 4" />
      </g>
    </g>
  }
  const factors = ({ x, y, iw, ih }: ScatterScales) => {
    const grid = range(0.02, 1.8, 0.01)
    return <g pointerEvents="none">
      <clipPath id="xat-fac-clip"><rect width={iw} height={ih} /></clipPath>
      <g clipPath="url(#xat-fac-clip)">
        <path d={pathOf(grid.map((t) => [x(t), y(t < ceiling ? 1 / (1 - t / ceiling) : NaN)]))} fill="none" stroke={cCurve} strokeWidth={2.5} />
        <path d={pathOf(grid.map((t) => [x(t), y(invS(t) / t)]))} fill="none" stroke={cScreen} strokeWidth={2.5} strokeDasharray="7 4" />
        <Marker orient="v" at={x(d.applied.addis_median_tau)} from={0} to={ih} color={INK.negative} label={`Addis ${fmt(d.applied.addis_median_tau, 2)}`} labelSide="left" />
        <Marker orient="v" at={x(d.applied.delhi_median_tau)} from={0} to={ih} color={INK.muted} label={`Delhi ${fmt(d.applied.delhi_median_tau, 2)}`} labelSide="left" />
        <Marker orient="v" at={x(d.settings.limit_tau)} from={0} to={ih} color={cScreen} label={`limit ${fmt(d.settings.limit_tau, 2)}`} labelSide="right" labelDy={14} />
      </g>
    </g>
  }
  const at = (t: number) => ({ c: t < ceiling ? 1 / (1 - t / ceiling) : NaN, s: invS(t) / t })
  const fa = at(d.applied.addis_median_tau), fd = at(d.applied.delhi_median_tau)
  // the gallery's scrub field (drag sideways, click to type, arrow keys); the range is open-ended for the drag and
  // clamped here, as the Rolling window does, so the tinted bar can show the value on the old log scale
  const slider = (label: string, value: number, r: [number, number], step: number, onChange: (v: number) => void, disabled = false) => (
    <span className="control" title={`${label}: drag sideways or click to type, ${r[0]} to ${r[1]} (the bar shows where it sits on a log scale)${disabled ? '. Set by τ∞ while "α follows τ∞" is on' : ''}`}>
      {label}
      <ScrubField label={label} value={value} min={r[0]} step={step} pixelsPerStep={1.5} width={84} disabled={disabled}
        fill={logFill(value, ...r)} format={(v) => fmt(v, v < 10 ? 2 : v < 100 ? 1 : 0)}
        onChange={(v) => onChange(Math.min(r[1], Math.max(r[0], v)))} />
    </span>
  )
  const short: Record<string, string> = { rest: 'Nov–Jun', all: 'All months', published: 'Published', fire: 'Jul–Oct', csn: 'CSN' }
  return (
    <ChartFrame id="xat-families" equations={<CurveInspection d={d} ceiling={ceiling} alpha={alpha} />} source={source('Families')} provenance={runLine(d)}
      title="Both families on IMPROVE and CSN" finding="Move τ∞ and α and watch them track each other"
      subtitle={`Left: group medians (black) with our curve at τ∞ (solid) and White’s screen at α (dashed), each with its scale fitted to these medians (a for IMPROVE against TOR EC; a constant between the networks for CSN); dotted grey is the straight line with the curve’s scale. Right: the correction factor each multiplies Fabs by, against the filter’s HIPS optical depth. IMPROVE sets: standard 3.53 cm² deposits grouped by the previous sample’s TOR EC loading; CSN: 2,372 daily pairs at four cities grouped by IMPROVE’s TOR EC that day.`}
      controls={<>
        <Segmented label="Data" value={ds.key} options={keys} optionLabel={(k) => short[k] ?? k} onChange={setSet} />
        {slider('τ∞', ceiling, T_RANGE, 0.01, (v) => setT(v.toFixed(3)))}
        {slider('α', alpha, A_RANGE, 0.1, (v) => setA(v.toFixed(3)), link)}
        <Toggle label="α follows τ∞" checked={link} onChange={(v) => setLink(v ? '1' : '0')} title="Set α to the best match for τ∞ (over τ 0 to 1.5)" />
      </>}>
      <div className="plot-pair">
        <div style={{ flex: '1 1 300px', minWidth: 0, maxWidth: SIDE + 80 }}>
          <ScatterPlot title={ds.label} points={points} xLabel={ds.x_label} yLabel="HIPS optical depth τ (IMPROVE)" xDomain={[0, xmax]} yDomain={[0, tmax]} nice={false} maxSide={SIDE} note={false} under={lines} />
        </div>
        <div style={{ flex: '1 1 300px', minWidth: 0, maxWidth: SIDE + 80 }}>
          <ScatterPlot title="Correction factor on a filter" points={[]} xLabel="HIPS optical depth τ of the filter" yLabel="Factor on Fabs (true ÷ reported)" xDomain={[0, 1.8]} yDomain={[1, 4]} nice={false} maxSide={SIDE} note={false} under={factors} />
        </div>
      </div>
      <Key items={[{ label: `our curve, τ∞ ${f2(ceiling)}: misses the medians by ${pct(fitC.rms, 1)}`, color: cCurve, kind: 'line' }, { label: `White’s screen, α ${fmt(alpha, 1)}: misses by ${pct(fitS.rms, 1)}`, color: cScreen, kind: 'dash' }, { label: 'group medians', color: INK.text, kind: 'dot' }]} />
      <Note>Best on these medians: curve τ∞ {infText(ds.curve.best)} ({pct(ds.curve.rms_log, 1)}), screen α {infText(ds.screen.best, 1)} ({pct(ds.screen.rms_log, 1)}); ΔAIC screen − curve {signed(ds.screen.aic - ds.curve.aic, 1)} (under about 2 cannot be told apart). At these settings the median Addis filter is corrected × {f2(fa.c)} by the curve and × {f2(fa.s)} by the screen; the median Delhi filter × {f2(fd.c)} and × {f2(fd.s)}.</Note>
    </ChartFrame>
  )
}

// ------------------------------------------------------------------ Addis and Delhi
function Consequences({ d }: { d: AlphaTau }) {
  const a = d.applied
  return (
    <ChartFrame id="xat-addis" source={source('Consequences')} provenance={runLine(d)}
      title="Each candidate at Addis and Delhi" finding="What each candidate does to the median Addis and Delhi filter and to the Addis fit"
      subtitle={`The factor each correction multiplies Fabs by on the median Addis filter (τ ${fmt(a.addis_median_tau, 2)}, ${a.addis_n} filters with FTIR EC), the median Delhi filter (τ ${fmt(a.delhi_median_tau, 2)}, ${a.delhi_n}) and a filter at τ ${d.settings.cut}; then FTIR EC on HIPS BC (Fabs ÷ ${a.mac}) corrected filter by filter at Addis, Deming λ ${a.lambda}, and the MAC at which its slope is 1 (MAC ÷ slope). “Matched” is the other family’s best match over the Addis range.`}>
      <div className="closeout-table-scroll" role="region" aria-label="Addis and Delhi under each correction" tabIndex={0}>
        <table className="census-table" data-export="text">
          <thead><tr><th>Correction</th><th>× Addis</th><th>× Delhi</th><th>× at τ {d.settings.cut}</th><th>Addis fit</th><th>MAC for slope 1</th><th>No answer</th><th>Matched</th></tr></thead>
          <tbody>{a.rows.map((r) => (
            <tr key={r.key} style={r.key === 'c_pub' || r.key === 's10' ? { fontWeight: 600 } : undefined}>
              <td>{r.label}</td><td>{f2(r.factor_addis)}</td><td>{f2(r.factor_delhi)}</td><td>{f2(r.factor_cut)}</td>
              <td>{f2(r.slope)}x {r.intercept < 0 ? '−' : '+'} {f2(Math.abs(r.intercept))}</td><td>{fmt(r.mac, 1)}</td><td>{r.past || ''}</td>
              <td>{r.matched ? `${r.kind === 'curve' ? 'α' : 'τ∞'} ${infText(r.matched.value, r.kind === 'curve' ? 1 : 2)} (${pct(r.matched.rms, 0)})` : ''}</td>
            </tr>))}</tbody>
        </table>
      </div>
      <Note summary="The Addis MAC depends on the chosen correction.">The Addis MAC is not one result: it follows the size of the correction, here from {fmt(Math.min(...a.rows.filter((r) => r.kind !== 'none' && r.past === 0 && r.mac < 30).map((r) => r.mac)), 1)} to {fmt(Math.max(...a.rows.filter((r) => r.kind !== 'none' && r.past === 0 && r.mac < 30).map((r) => r.mac)), 1)} for the corrections that answer every filter and stay under 30. α 10 and τ∞ 3.26 give the same factor on the median Addis filter, but the screen corrects the middle of the range less and the darkest filters more, so it leaves a smaller slope and an intercept nearer 0. These use IMPROVE’s screen and sampler; SPARTAN’s are not known.</Note>
    </ChartFrame>
  )
}

// ------------------------------------------------------------------ shares past each cut
function SharesChart({ d }: { d: AlphaTau }) {
  const [by, setBy] = useSearchParam<'month' | 'year'>('xat.by', 'month', ['month', 'year'])
  const [cut, setCut] = useSearchParam<'cut' | 'limit'>('xat.cut', 'cut', ['cut', 'limit'])
  const colors: Record<string, string> = { meeting_rural: INK.muted, rural: RESEARCH_SERIES[2], city: RESEARCH_SERIES[1], urban: RESEARCH_SERIES[3] }
  const col = cut === 'cut' ? 'past_cut' : 'past_limit'
  const label = cut === 'cut' ? `τ ${d.settings.cut}` : `τ ${fmt(d.settings.limit_tau, 3)}`
  const series: SweepSeries[] = d.shares[by].map((s) => ({
    id: s.key, label: POP_LABEL[s.key], color: colors[s.key], width: s.key === 'meeting_rural' ? 1.25 : 2, dash: s.key === 'meeting_rural' ? '4 3' : undefined, r: 2.5,
    points: s.rows.map((r) => {
      const k = (r as Record<string, number>)[by]
      const v = (r as Share)[col]
      return { x: by === 'month' ? MONTHS[k - 1] : k, y: v > 0 ? 100 * v : null,
        tip: [`${POP_LABEL[s.key]}, ${by === 'month' ? MONTHS[k - 1] : k}`, `${pct(v, 2)} past ${label}`, `${(cut === 'cut' ? r.n_cut : r.n_limit).toLocaleString()} of ${r.n.toLocaleString()} filters`] }
    }),
  }))
  const m = (k: string) => d.shares.meeting.find((s) => s.key === k)!
  return (
    <ChartFrame id="xat-shares" source={source('SharesChart')} provenance={runLine(d)}
      title="Filters past each cut by month and year" finding="The darkest rural filters peak in fire season, the 7 % do not"
      subtitle={`Every IMPROVE filter with TOR EC and HIPS on a standard 3.53 cm² deposit, 2005–2025. “Six urban sites”: ${d.settings.urban.join(', ')}. “Other city sites”: ${d.settings.city.join(', ')} (New York, Washington DC, Baltimore, Chicago, Detroit, Houston, Rubidoux, Nogales and Baengnyeong Island, Korea), which the meeting counted as rural. τ 0.45 is the gallery’s cut; τ ${fmt(d.settings.limit_tau, 3)} is the pixelation limit of IMPROVE’s screen.`}
      controls={<>
        <Segmented label="By" value={by} options={['month', 'year'] as const} onChange={setBy} />
        <Segmented label="Past" value={cut} options={['cut', 'limit'] as const} optionLabel={(c) => (c === 'cut' ? `τ ${d.settings.cut}` : `τ ${fmt(d.settings.limit_tau, 2)}`)} onChange={setCut} />
      </>}>
      <SweepPlot series={series} xScale={by === 'month' ? 'point' : 'linear'} yScale="log" xLabel={by === 'month' ? 'calendar month' : 'year'} yLabel={`% of filters past ${label}`} height={280} />
      <Key items={series.map((s) => ({ label: s.label, color: s.color, kind: s.dash ? 'dash' as const : 'line' as const }))} />
      <div className="closeout-table-scroll" role="region" aria-label="Shares as quoted at the meeting" tabIndex={0} style={{ marginTop: 10 }}>
        <table className="census-table" data-export="text">
          <thead><tr><th>Filters with a previous sample (the meeting’s set)</th><th>Filters</th><th>Past τ {d.settings.cut}</th><th>Past τ {fmt(d.settings.limit_tau, 3)}</th></tr></thead>
          <tbody>{['meeting_rural', 'rural', 'city', 'urban'].map((k) => { const s = m(k); return (
            <tr key={k}><td>{s.label}</td><td>{s.n.toLocaleString()}</td><td>{pct(s.past_cut, 1)} ({s.n_cut.toLocaleString()})</td><td>{pct(s.past_limit, 2)} ({s.n_limit.toLocaleString()})</td></tr>) })}</tbody>
        </table>
      </div>
    </ChartFrame>
  )
}

// ------------------------------------------------------------------ the smoke flag
function SmokeTable({ d }: { d: AlphaTau }) {
  const pops = ['meeting_rural', 'rural', 'city', 'urban']
  const bands: [string, string][] = [['all', 'all filters (base rate)'], ['past_cut', `past τ ${d.settings.cut}`], ['past_limit', `past τ ${fmt(d.settings.limit_tau, 3)}`]]
  const get = (p: string, b: string) => d.smoke.find((s) => s.pop === p && s.band === b)
  const region = d.shares.rural_region
  return (
    <ChartFrame id="xat-smoke" source={source('SmokeTable')} provenance={runLine(d)}
      title="Smoke flags on the dark filters" finding="How many of the dark filters carry a smoke flag that does not use HIPS"
      subtitle={`Smoke-flagged: TOR OC/EC ≥ ${d.settings.ocec_smoke} (organic-rich) and a western state (${d.settings.west.join(', ')}) in July to October. Both rules are the HIPS-free parts of improve_smoke_event_qc.ipynb, whose own smoke score uses HIPS and so cannot test it. On light filters OC/EC is high anyway, so compare each share with its base rate.`}>
      <div className="closeout-table-scroll" role="region" aria-label="Smoke flags among dark filters" tabIndex={0}>
        <table className="census-table" data-export="text">
          <thead><tr><th>Sites</th><th>Filters</th>{bands.map(([, l]) => <th key={l}>Smoke-flagged, {l}</th>)}<th>Western Jul–Oct, past τ {fmt(d.settings.limit_tau, 3)}</th><th>Median OC/EC past τ {fmt(d.settings.limit_tau, 3)}</th></tr></thead>
          <tbody>{pops.map((p) => (
            <tr key={p}><td>{POP_LABEL[p]}</td><td>{get(p, 'all')?.n.toLocaleString()}</td>
              {bands.map(([b]) => { const s = get(p, b); return <td key={b}>{s ? `${pct(s.wildfire, 0)} of ${s.n.toLocaleString()}` : ''}</td> })}
              <td>{pct(get(p, 'past_limit')?.westfire, 0)}</td><td>{fmt(get(p, 'past_limit')?.ocec_median, 1)}</td></tr>))}</tbody>
        </table>
      </div>
      <div className="closeout-table-scroll" role="region" aria-label="Rural shares by region and season" tabIndex={0} style={{ marginTop: 14 }}>
        <table className="census-table" data-export="text">
          <thead><tr><th>Rural sites (no city or urban site)</th><th>Filters</th><th>Past τ {d.settings.cut}</th><th>Past τ {fmt(d.settings.limit_tau, 3)}</th></tr></thead>
          <tbody>{region.map((r) => <tr key={r.key}><td>{r.region === 'West' ? 'Western US' : 'Elsewhere'}, {r.season}</td><td>{r.n.toLocaleString()}</td><td>{pct(r.past_cut, 1)} ({r.n_cut.toLocaleString()})</td><td>{pct(r.past_limit, 2)} ({r.n_limit.toLocaleString()})</td></tr>)}</tbody>
        </table>
      </div>
    </ChartFrame>
  )
}

function SmokeCeiling({ d }: { d: AlphaTau }) {
  const keys = ['all', 'rest', 'fire', 'no_wildfire', 'no_westfire', 'wildfire_only', 'fire_east', 'fire_west', 'no_organic', 'rest_no_organic', 'fire_no_organic', 'rural_all', 'rural_no_wildfire', 'city_urban']
  const TOP = 12
  const rows = keys.flatMap((k) => d.refits.filter((r) => r.key === k)).map((r) => ({
    key: r.key, label: r.label, bold: ['rest', 'no_wildfire', 'wildfire_only'].includes(r.key),
    color: r.key === 'rest' ? RESEARCH_SERIES[0] : r.key === 'no_wildfire' ? RESEARCH_SERIES[2] : r.key === 'wildfire_only' ? RESEARCH_SERIES[3] : INK.text,
    values: { t: { v: Math.min(r.tau_inf, TOP), lo: r.lo, hi: Math.min(num(r.hi), TOP) } },
    tip: [r.label, `τ∞ ${f2(r.tau_inf)} [${f2(r.lo)}, ${infText(r.hi)}]`, `${r.filters.toLocaleString()} filters, ${r.sites} sites, ${r.groups} groups`, `darkest group τ ${fmt(r.darkest_tau, 2)} at ${fmt(r.darkest_loading, 1)} µg`, `Fabs per EC ${fmt(r.fabs_per_ec, 1)} m²/g on light filters`],
    note: r.filters.toLocaleString(),
  }))
  const pick: [string, string][] = [['no_wildfire', RESEARCH_SERIES[2]], ['wildfire_only', RESEARCH_SERIES[3]], ['city_urban', RESEARCH_SERIES[1]], ['rest', RESEARCH_SERIES[0]]]
  const series: SweepSeries[] = pick.flatMap(([k, color]) => d.refits.filter((r) => r.key === k).map((r) => ({
    id: k, label: `${r.label} (τ∞ ${f2(r.tau_inf)})`, color, width: 2, r: 2.5,
    points: r.medians.map(([L, t, n]) => ({ x: L, y: t / (d.settings.a_per_ug * L), tip: [r.label, `median TOR EC ${fmt(L, 1)} µg, τ ${fmt(t, 3)}`, `HIPS per EC ${fmt(t / (d.settings.a_per_ug * L), 2)} of the light-filter value`, `${n.toLocaleString()} filters`] })),
  })))
  return (
    <ChartFrame id="xat-smoke-ceiling" source={source('SmokeCeiling')} provenance={runLine(d)}
      title="The ceiling without smoke-flagged filters" finding="Without them the all-month ceiling is November to June’s: the fire-season bend is in the smoke"
      subtitle={`The published ceiling fit (groups by the previous sample’s TOR EC loading, 17 edges, standard deposits, ${d.settings.fit_from}–2025) refitted on each set, with 90 % intervals from ${d.settings.n_boot} site resamples; intervals past ${TOP} are drawn to ${TOP}. Below: each group’s HIPS per unit TOR EC, τ ÷ (${d.settings.a_per_ug} × TOR EC loading), 1 on light filters, against the group’s TOR EC loading: a loading effect pulls it down as the filter darkens.`}>
      <Forest rows={rows} labelWidth={300} noteWidth={70} panels={[{ key: 't', label: 'ceiling τ∞', fmt: f2, domain: [0.8, TOP] }]} />
      <SweepPlot series={series} xScale="log" xLabel="TOR EC on the filter (µg), group median" yLabel="HIPS per EC (1 = light filters)" yDomain={[0.4, 1.15]} height={260} />
      <Key items={series.map((s) => ({ label: s.label, color: s.color, kind: 'line' as const }))} />
    </ChartFrame>
  )
}
