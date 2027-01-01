import { FormulaGraph } from '@/components/FormulaGraph'
import { hipsResponse, siteFitGraph } from '@/lib/hipsEquations'
import { useId, useMemo, useState } from 'react'
import { ChartFrame, ExplainOnly, Note, ReadingNote, Segmented, Select } from '@/components/ChartFrame'
import { FindingsList } from '@/components/Findings'
import { Tex } from '@/components/Tex'
import { IntervalStrip, type IntervalBlock } from '@/components/IntervalStrip'
import { f2, fmt } from '@/lib/format'
import { INK } from '@/lib/theme'
import { useSearchParam } from '@/lib/url'
import { Scatter, sourceOf, useXp, type XpBase } from './shared'

/**
 * Which ceiling, and one per site? (30 Nov 2026): every HIPS ceiling τ∞ estimate by what it is calibrated against, what each does
 * to Addis and Delhi, the ceiling against the aethalometers per site, and per-site ceilings against FTIR EC.
 * gallery/data/export_hips_ceiling_evidence.py; notebook research/improve_hips_offset/tau_ceiling_evidence_20261130.ipynb.
 */

type Num = number | null
type Basis = 'IMPROVE' | 'CSN' | 'SPARTAN'
interface Side { slope: number; intercept: number; mac: Num; filters: number; past: number; median_factor: Num }
interface Est {
  key: string; label: string; basis: Basis; against: string; tau_inf: Num; lo: Num; hi: Num; n: number; n_what: string; doc: string; how: string; bias: string
  addis?: Side; delhi?: Side; alpha?: number; eiv_corrected?: Num
}
interface Cov { n: number; min: number; p10: number; p50: number; p90: number; max: number; share_over: number }
interface Model { a: number; tau_inf: Num; c: Num; aic: number; delta_aic: number }
interface Models { line: Model; line_offset: Model; ceiling: Model; ceiling_offset: Model; bend_identified: boolean }
interface AethFit { key: string; label: string; channel: string; k: Num; a: number; tau_inf: Num; lo: Num; hi: Num; share_no_ceiling: number; loglog: number; rms_log: number }
interface AethSite {
  code: string; label: string; source: string; note: string; meta: Record<string, string | number>; coverage: Cov; informative: boolean; a_published: number
  primary: string; fits: AethFit[]; eiv: { sigma_x: Num; tau_inf_corrected: Num }; models: Models
  offset: { tau_inf: Num; c: Num; lo: Num; hi: Num }; points: { id: string; x: number; tau: number }[]
}
interface FtirSite {
  code: string; name: string; a: number; tau_inf: Num; lo: Num; hi: Num; coverage: Cov; informative: boolean; models: Models
  off_tau_inf: Num; off_c: Num; off_lo: Num; off_hi: Num; volume_cv: number; share_tau_var_from_volume: number; factor_p90: Num; factor_p90_published: number
}
interface AicRow { key: string; label: string; loglik: number; params: number; aic: number; delta_aic: number; tau_inf: Num }
interface Cmp {
  label: string; offset: boolean; sites: string[]; filters: number; shared: { tau_inf: number; lo: number; hi: number; profile_lo: Num; profile_hi: Num }
  lr: { stat: number; df: number; p: number }; aic: AicRow[]; heterogeneity: { sites: number; pooled: number; Q: number; df: number; p: number; I2: number }
}
interface Verdict {
  recommended: { lo: number; hi: number; addis_mac_lo: number; addis_mac_hi: number; addis_intercept_lo: number; addis_intercept_hi: number; delhi_mac_lo: number; delhi_mac_hi: number }
  disagreement: Record<string, number>; aeth_informative: string[]; aeth_uninformative: string[]; ftir_informative: string[]
  ftir_bend_not_identified: string[]; ftir_below_1: string[]; ftir_range: [number, number]
}
interface EvidenceData extends XpBase {
  settings: { tau_inf_published: number; lambda: number; mac: number; tau_informative: number; min_n: number; n_boot: number; addis_median_tau: number; addis_filters: number; delhi_filters: number }
  estimates: Est[]
  disagreement: { against: string; rows: { key: string; label: string; tau_inf: number; z: number; z_eiv_corrected?: number }[] }
  mac: { tau_inf: number[]; addis: { mac: Num[]; intercept: Num[] }; delhi: { mac: Num[]; intercept: Num[] }; measured: { addis: Side; delhi: Side } }
  aeth: AethSite[]
  ftir: { sites: FtirSite[]; comparisons: Cmp[] }
  site_ceilings: Record<string, { tau_inf: Num; lo: Num; hi: Num; n: number; basis: string }>
  verdict: Verdict
}

const source = sourceOf('CeilingEvidenceStudy')
const runLine = (d: EvidenceData) => `export_hips_ceiling_evidence.py · ${d.generated.slice(0, 10)} · tau_ceiling_evidence_20261130.ipynb`
const BASIS_LABEL: Record<Basis, string> = {
  IMPROVE: 'IMPROVE: HIPS against TOR EC (IMPROVE’s screen and sampler)',
  CSN: 'CSN: IMPROVE HIPS against CSN HIPS on the same days (no TOR)',
  SPARTAN: 'SPARTAN-internal: SPARTAN filters against SPARTAN’s own references',
}
const basisColor = (b: Basis) => (b === 'IMPROVE' ? INK.accent : b === 'CSN' ? INK.good : INK.negative)
const ci = (v: Num, lo: Num, hi: Num) => (v == null ? 'none' : `${f2(v)} [${lo == null ? '…' : f2(lo)}, ${hi == null ? 'none' : f2(hi)}]`)
const macText = (m: Num | undefined) => (m == null ? '—' : m > 200 ? '> 200' : fmt(m, 1))

export function CeilingEvidenceStudy() {
  const { data, state } = useXp<EvidenceData>('hips_ceiling_evidence', 'Which ceiling, and one per site?')
  if (!data) return <>{state}</>
  return <>
    <CurrentPosition d={data} />
    <Findings d={data} />
    <EstimateForest d={data} />
    <EstimateTable d={data} />
    <Biases d={data} />
    <AethFits d={data} />
    <FtirForest d={data} />
    <AicTable d={data} />
  </>
}

/**
 * What was decided after this page's evidence was collected (docs/notes/hips-ceiling-position-2026-12-03.md), always shown:
 * the recommendation below is the 30 Nov note's and was not the one adopted.
 */
function CurrentPosition({ d }: { d: EvidenceData }) {
  const rec = d.verdict.recommended
  return <section className="panel" id="ce-position">
    <p className="subtitle" style={{ margin: 0 }}><strong>Where this stands since 3 December:</strong> the gallery works at a ceiling of 2.26, IMPROVE’s
      published value, and quotes 1.9 to 2.6 as the range. For Addis that is a MAC of 18 [14, 30] m²/g and an intercept of 0.0 [−0.8, +1.2] µg/m³. The evidence
      on this page is from 30 November. It recommended {f2(rec.lo)} to {f2(rec.hi)}, which that range contains, and it left Beijing open; Beijing has since
      been dropped as evidence. Whether the ceiling should depend on what is on the filter is still being decided.</p>
  </section>
}

function Findings({ d }: { d: EvidenceData }) {
  const E = Object.fromEntries(d.estimates.map((e) => [e.key, e]))
  const v = d.verdict, rec = v.recommended
  const aeth = Object.fromEntries(d.aeth.map((s) => [s.code, s]))
  const prim = (s: AethSite) => s.fits.find((f) => f.key === s.primary)!
  const [c0, c1] = d.ftir.comparisons
  const nj = E.improve_rest, tape = E.aeth_ETAD_ir_tape
  const name = (c: string) => d.ftir.sites.find((s) => s.code === c)?.name.split(',')[0] ?? c
  return (
    <ExplainOnly>
      <ChartFrame id="ce-findings" title="Which ceiling, and one per site? Short answers" exportable={false}>
        <FindingsList note={<>{runLine(d)}. The curve is <Tex>{String.raw`\tau = aL/(1 + aL/\tau_\infty)`}</Tex>: <Tex>\tau</Tex> is HIPS optical depth (Fabs × volume ÷ 353 on SPARTAN’s 3.53 cm² deposit), <Tex>L</Tex> the reference loading on the filter (µg), <Tex>a</Tex> the absorption per µg of that reference (free in every fit here, 0.0372 /µg for IMPROVE TOR EC), <Tex>{String.raw`\tau_\infty`}</Tex> the ceiling (smaller is a stronger loading effect). <Tex>\alpha</Tex> is White et al.’s (2025) screen contrast. MAC for slope 1 = 10 ÷ the Deming slope of FTIR EC on HIPS BC linearised with the ceiling.</>}>
          <li><strong>The IMPROVE November to June ceiling and SPARTAN’s own disagree, after errors.</strong> IMPROVE Nov–Jun against TOR: {ci(nj.tau_inf, nj.lo, nj.hi)}. Addis HIPS against its self-calibrated aethalometer: {ci(tape.tau_inf, tape.lo, tape.hi)}, {f2(v.disagreement.aeth_ETAD_ir_tape)} standard errors away on the 1/τ∞ scale; still {f2(v.disagreement.aeth_ETAD_eiv)} after the largest correction for errors in x the scatter allows ({f2(E.aeth_ETAD_eiv.tau_inf)}), and {f2(v.disagreement.aeth_ETAD_offset)} with an offset term ({ci(E.aeth_ETAD_offset.tau_inf, E.aeth_ETAD_offset.lo, E.aeth_ETAD_offset.hi)}). Delhi’s run lengths (same air, 2 to 4× the loading): {ci(E.delhi_runlength_pm.tau_inf, E.delhi_runlength_pm.lo, E.delhi_runlength_pm.hi)} against PM₂.₅, {ci(E.delhi_runlength_ec.tau_inf, E.delhi_runlength_ec.lo, E.delhi_runlength_ec.hi)} against FTIR EC.</li>
          <li><strong>Which way the biases push.</strong> Errors in x push every SPARTAN fit low, but only to about {f2(rec.hi)} at most. Fire-season samples push IMPROVE low, yet CSN, which needs no TOR, splits only {f2(E.csn_curve_rest.tau_inf)} (Nov–Jun) against {f2(E.csn_curve_fire.tau_inf)} (Jul–Oct): the 3.26 is mostly TOR’s. IMPROVE’s screen and 4.6× faster face velocity do not transfer to SPARTAN in either direction.</li>
          <li><strong>Recommendation: SPARTAN’s own filters define the ceiling.</strong> Addis HIPS against the aethalometer (tape-step k, no FTIR, a free, the Red channel at HIPS’s wavelength agrees) gives τ∞ {f2(rec.lo)} to {f2(rec.hi)}: Addis MAC for slope 1 {fmt(rec.addis_mac_hi, 1)} to {fmt(rec.addis_mac_lo, 1)} (intercept +{f2(rec.addis_intercept_hi)} to +{f2(rec.addis_intercept_lo)}), Delhi {fmt(rec.delhi_mac_hi, 1)} to {fmt(rec.delhi_mac_lo, 1)}. IMPROVE all months ({f2(E.improve_groups.tau_inf)}) and CSN with a network constant ({f2(E.csn_curve_all.tau_inf)}) sit at its top and corroborate it; IMPROVE Nov–Jun ({f2(nj.tau_inf)}, Addis MAC {macText(nj.addis?.mac)}) and α 10 (equivalent {f2(E.white_alpha10.tau_inf)}) do not fit SPARTAN’s data. The paired light/dark experiment settles it.</li>
          <li><strong>Per site against the aethalometers: one ceiling.</strong> Addis {ci(prim(aeth.ETAD).tau_inf, prim(aeth.ETAD).lo, prim(aeth.ETAD).hi)} and Delhi {ci(prim(aeth.INDH).tau_inf, prim(aeth.INDH).lo, prim(aeth.INDH).hi)} agree. Pasadena never passes τ {f2(aeth.USPA.coverage.p90)} at its 90th percentile and cannot identify a ceiling. Beijing ({ci(prim(aeth.CHTS).tau_inf, prim(aeth.CHTS).lo, prim(aeth.CHTS).hi)}) bends at τ under {f2(aeth.CHTS.coverage.max)}, where an offset decides the fit; it is the one open case.</li>
          <li><strong>Per site against FTIR EC the ceilings differ ({f2(v.ftir_range[0])} to {f2(v.ftir_range[1])}), but not as a loading effect.</strong> A ceiling per site beats one shared ceiling ({ci(c0.shared.tau_inf, c0.shared.lo, c0.shared.hi)}) by {fmt(c0.aic.find((r) => r.key === 'shared')!.delta_aic, 0)} AIC, and by {fmt(c1.aic.find((r) => r.key === 'shared')!.delta_aic, 0)} with an offset per site. But at {v.ftir_bend_not_identified.length} of {v.ftir_informative.length} sites a straight line with an offset fits as well (Addis among them), and {v.ftir_below_1.map(name).join(', ')} fit ceilings under 1, a correction no loading data show. The spread is how FTIR EC relates to HIPS absorption (composition, offsets), which a per-site ceiling would fold into the HIPS correction. Keep one ceiling; the per-site values are a diagnostic.</li>
        </FindingsList>
      </ChartFrame>
    </ExplainOnly>
  )
}

function EstimateForest({ d }: { d: EvidenceData }) {
  const [site, setSite] = useSearchParam<string>('ce-forest.site', 'addis', ['addis', 'delhi'])
  const rec = d.verdict.recommended
  const blocks: IntervalBlock[] = (['IMPROVE', 'CSN', 'SPARTAN'] as Basis[]).map((b) => ({
    key: b, title: BASIS_LABEL[b], color: basisColor(b),
    rows: d.estimates.filter((e) => e.basis === b && e.tau_inf != null).map((e) => {
      const side = site === 'addis' ? e.addis : e.delhi
      const mac = side?.mac ?? null
      return {
        key: e.key, label: e.label, note: `MAC ${macText(mac)}`,
        tip: [e.label, `τ∞ ${ci(e.tau_inf, e.lo, e.hi)}, ${e.n.toLocaleString()} ${e.n_what}`, `against: ${e.against}`, `${site === 'addis' ? 'Addis' : 'Delhi'}: ${side ? `${f2(side.slope)}x ${side.intercept >= 0 ? '+' : '−'} ${f2(Math.abs(side.intercept))}, MAC for slope 1 ${macText(mac)}${side.past ? `, ${side.past} filters past the ceiling` : ''}` : '—'}`, `earlier docs: ${e.doc}`, e.how, ...(e.bias ? [`bias: ${e.bias}`] : [])],
        marks: [
          [{ mid: e.tau_inf, lo: e.lo, hi: e.hi, color: basisColor(b), shape: e.lo == null ? 'hollow' as const : 'dot' as const }],
          [{ mid: mac != null && mac <= 50 ? mac : null, color: basisColor(b), shape: e.lo == null ? 'hollow' as const : 'dot' as const }],
        ],
      }
    }),
  }))
  return (
    <ChartFrame id="ce-forest" source={source('EstimateForest')} provenance={runLine(d)}
      title="Every τ∞ estimate and the MAC it implies" finding="Every τ∞ estimate, by what it is calibrated against, and the MAC each implies"
      subtitle={`Left: the ceiling τ∞ with its 90 % interval (hollow: no interval; White’s α turned into the ceiling with the same correction at the median Addis τ ${f2(d.settings.addis_median_tau)}). Right: the MAC (m²/g) at which FTIR EC regressed on HIPS BC linearised with that ceiling has slope 1 (10 ÷ slope, Deming λ ${d.settings.lambda}), off the scale past 50. The reference line is IMPROVE’s published ${f2(d.settings.tau_inf_published)}; the dashed one the top of SPARTAN’s aethalometer bracket (${f2(rec.lo)} to ${f2(rec.hi)}). As measured (no ceiling): Addis MAC ${macText(d.mac.measured.addis.mac)}, Delhi ${macText(d.mac.measured.delhi.mac)}.`}
      controls={<Segmented label="MAC at" value={site} options={['addis', 'delhi']} optionLabel={(s) => (s === 'addis' ? `Addis (${d.settings.addis_filters})` : `Delhi (${d.settings.delhi_filters})`)} onChange={setSite} />}>
      <IntervalStrip blocks={blocks} labelWidth={300} rowHeight={22} noteWidth={70} minPanelWidth={220}
        panels={[
          { label: 'ceiling τ∞ (90 % interval)', reference: d.settings.tau_inf_published, domain: [0.5, 5], marker: { value: rec.hi, label: 'SPARTAN aethalometer, top' }, format: f2 },
          { label: `${site === 'addis' ? 'Addis' : 'Delhi'} MAC for slope 1 (m²/g)`, reference: 10, domain: [0, 50], format: (v) => fmt(v, 1) },
        ]} />
      <ReadingNote>Hover a row for what it is calibrated against, its value in the earlier docs, whether it is refitted here from the committed medians or copied (estimates that need every IMPROVE sample), and its known bias.</ReadingNote>
    </ChartFrame>
  )
}

function EstimateTable({ d }: { d: EvidenceData }) {
  const side = (s?: Side) => (s ? `${f2(s.slope)}x ${s.intercept >= 0 ? '+' : '−'} ${f2(Math.abs(s.intercept))}` : '—')
  return (
    <ChartFrame id="ce-table" source={source('EstimateTable')} provenance={runLine(d)} exportable={false}
      title="The evidence table"
      subtitle={`n counts filters (IMPROVE, SPARTAN), daily pairs (CSN) or site groups. Addis: the ${d.settings.addis_filters} filters with FTIR EC of every earlier Addis fit; Delhi: its ${d.settings.delhi_filters}. “Past” counts Addis filters darker than the ceiling, which cannot be linearised.`}>
      <div className="closeout-table-scroll" role="region" aria-label="Ceiling estimates" tabIndex={0}>
        <table className="census-table" data-export="text">
          <thead><tr><th>Basis</th><th>Estimate</th><th>τ∞ [90 %]</th><th>n</th><th>Calibrated against</th><th>Earlier docs</th><th>Addis fit</th><th>Addis MAC</th><th>Past</th><th>Delhi fit</th><th>Delhi MAC</th></tr></thead>
          <tbody>{d.estimates.map((e) => (
            <tr key={e.key}>
              <td style={{ color: basisColor(e.basis), fontWeight: 600 }}>{e.basis}</td><td>{e.label}</td><td>{ci(e.tau_inf, e.lo, e.hi)}</td>
              <td>{e.n.toLocaleString()} {e.n_what}</td><td>{e.against}</td><td>{e.doc}</td>
              <td>{side(e.addis)}</td><td>{macText(e.addis?.mac)}</td><td>{e.addis?.past ?? ''}</td><td>{side(e.delhi)}</td><td>{macText(e.delhi?.mac)}</td>
            </tr>))}</tbody>
        </table>
      </div>
    </ChartFrame>
  )
}

function Biases({ d }: { d: EvidenceData }) {
  const E = Object.fromEntries(d.estimates.map((e) => [e.key, e]))
  const ra = d.aeth.find((s) => s.code === 'ETAD')!
  const fit = (k: string) => ra.fits.find((f) => f.key === k)?.tau_inf
  const rows: [string, string, string, string][] = [
    ['Errors in the reference (x): scatter on x flattens log τ against log L at the dark end and reads as a bend', 'low', 'single-filter IMPROVE fits; grouping by own TOR; every SPARTAN fit',
      `Addis aethalometer ${f2(E.aeth_ETAD_ir_tape.tau_inf)} → at most ${f2(E.aeth_ETAD_eiv.tau_inf)} (all scatter beyond HIPS’s 4 % put on x, σ ${f2(ra.eiv.sigma_x)} in log)`],
    ['July to October samples (smoke: droplet deposits, TOR charring, brown carbon)', 'low', 'IMPROVE all months and 2017–2025',
      `against TOR Nov–Jun ${f2(E.improve_rest.tau_inf)}, Jul–Oct ${f2(E.improve_fire.tau_inf)}; against CSN only ${f2(E.csn_curve_rest.tau_inf)} and ${f2(E.csn_curve_fire.tau_inf)}`],
    ['IMPROVE’s screen and face velocity (6.5 L/min/cm², hole share 0.638) against SPARTAN’s mesh (1.4 L/min/cm², not known)', 'not known in advance (slower air should pattern less: higher)', 'any IMPROVE or CSN value used for SPARTAN', 'Addis bends at least as much as IMPROVE: the hardware does not transfer'],
    ['At constant volume a dark filter is a dirty day (Addis volume CV 1.5 %): composition moves with loading', 'either way', 'every within-site SPARTAN fit',
      `the Red channel (625 nm, near HIPS’s 633 nm) gives ${f2(fit('red_tape'))} against IR’s ${f2(fit('ir_tape'))}: not the aerosol’s wavelength dependence`],
    ['The aethalometer’s own loading compensation', 'either way, small', 'aethalometer fits',
      `Addis: none ${f2(fit('ir_bc1'))}, tape-step k ${f2(fit('ir_tape'))}, live DualSpot K ${f2(fit('ir_instrument'))}`],
    ['An offset in τ (HIPS blank, or absorption the reference misses: dust, brown carbon)', 'low if ignored', 'lightly loaded sites most',
      `Addis aethalometer with an offset ${ci(E.aeth_ETAD_offset.tau_inf, E.aeth_ETAD_offset.lo, E.aeth_ETAD_offset.hi)}; against FTIR EC the Addis curvature is an offset`],
  ]
  return (
    <ChartFrame id="ce-biases" source={source('Biases')} provenance={runLine(d)} exportable={false}
      title="Which way each known bias pushes the ceiling"
      subtitle={`IMPROVE November to June (${ci(E.improve_rest.tau_inf, E.improve_rest.lo, E.improve_rest.hi)}) against each SPARTAN estimate on the bend scale 1/τ∞, where the resampled intervals are close to symmetric: ${d.disagreement.rows.map((r) => `${r.label} ${f2(r.z)} SE`).join('; ')}.`}>
      <div className="closeout-table-scroll" role="region" aria-label="Biases" tabIndex={0}>
        <table className="census-table" data-export="text">
          <thead><tr><th>Bias</th><th>Pushes τ∞</th><th>Affects</th><th>Size here</th></tr></thead>
          <tbody>{rows.map((r) => <tr key={r[0]}>{r.map((c, i) => <td key={i}>{c}</td>)}</tr>)}</tbody>
        </table>
      </div>
      <ReadingNote>What settles it: two SPARTAN filters on the same air, one run a quarter of the time of the other at the same flow (Experimental, SPARTAN’s own HIPS curve, the power chart). It needs no TOR, no FTIR and no transfer from IMPROVE’s screen.</ReadingNote>
    </ChartFrame>
  )
}

function SiteEquations({ site, published }: { site: AethSite; published: number }) {
  const [id, setId] = useState(site.points[0].id)
  const p = site.points.find(row => row.id === id) ?? site.points[0]
  const fit = site.fits.find(row => row.key === site.primary)!
  const dag = useMemo(() => fit.tau_inf == null ? null : siteFitGraph({
    load: p.x, slope: fit.a, ceiling: fit.tau_inf, publishedSlope: site.a_published, published,
  }), [p, fit, site, published])
  return <>
    <div className="eq-context">
      <b>{site.label}</b>
      <Select label="Filter" options={site.points.map(row => row.id)} value={p.id} onChange={setId} />
      <span>Observed loading {fmt(p.x, 1)} µg · HIPS τ {fmt(p.tau, 3)}</span>
    </div>
    <p className="eq-hint">Compare the two predictions with the observation above. Each curve starts with its own fitted slope. Changing a ceiling here holds that slope fixed.</p>
    {!site.informative && <p className="eq-limit">This site’s observations span too little optical depth to establish a ceiling. Treat the site fit as exploratory.</p>}
    {dag ? <FormulaGraph key={p.id} dag={dag} label="HIPS predicted from aethalometer loading" /> : <p>This site has no finite fitted ceiling.</p>}
  </>
}

function AethFits({ d }: { d: EvidenceData }) {
  const curveClip = useId()
  const codes = d.aeth.map((s) => s.code)
  const [code, setCode] = useSearchParam<string>('ce-aeth.site', 'ETAD', codes)
  const s = d.aeth.find((x) => x.code === code) ?? d.aeth[0]
  const f = s.fits.find((x) => x.key === s.primary)!
  const T = d.settings.tau_inf_published
  const xmax = Math.max(...s.points.map((p) => p.x)) * 1.05
  const xs = useMemo(() => Array.from({ length: 80 }, (_, i) => (i / 79) * xmax), [xmax])
  const points = s.points.map((p) => ({ x: p.x, y: p.tau, id: p.id, color: INK.negative, r: 2.6, tip: [p.id, `aethalometer loading ${fmt(p.x, 1)} µg`, `HIPS τ ${fmt(p.tau, 3)}`] }))
  const curves = [
    { key: 'line', color: INK.identity, dash: '3 3', y: (x: number) => f.a * x, label: 'no bend (fitted a)' },
    ...(f.tau_inf != null ? [{ key: 'fit', color: INK.text, dash: undefined, y: (x: number) => hipsResponse(f.a * x, f.tau_inf!), label: `fitted, τ∞ ${f2(f.tau_inf)}` }] : []),
    { key: 'pub', color: INK.accent, dash: '6 3', y: (x: number) => hipsResponse(s.a_published * x, T), label: `published τ∞ ${f2(T)}, a refitted` },
  ]
  const ymax = Math.max(...s.points.map((p) => p.tau)) * 1.15
  return (
    <ChartFrame id="ce-aeth" equations={s.points.length > 0 && <SiteEquations key={s.code} site={s} published={T} />} source={source('AethFits')} provenance={runLine(d)}
      title="Against the aethalometers, site by site" finding="HIPS τ on the aethalometer’s loading"
      subtitle={`x: aethalometer BC over each filter’s window × the filter’s sampled volume (µg at the instrument’s own MAC; a is free, so only linearity matters). y: HIPS optical depth τ. Black: τ = aL/(1 + aL/τ∞) fitted, 90 % from ${d.settings.n_boot.toLocaleString()} filter resamples; blue dashed: the published ${f2(T)} with this site’s a; grey: no bend. A site whose τ stays under ${d.settings.tau_informative} cannot identify a ceiling.`}
      controls={<Segmented label="Site" value={code} options={codes} optionLabel={(k) => d.aeth.find((x) => x.code === k)!.label.split(' (')[0]} onChange={setCode} />}>
      <Scatter points={points} xLabel="aethalometer BC × volume (µg, instrument MAC)" yLabel="HIPS optical depth τ" maxSide={420} xDomain={[0, xmax]} yDomain={[0, ymax]} nice={false}
        over={({ x, y, iw, ih }) => <g pointerEvents="none">
          <defs><clipPath id={curveClip}><rect width={iw} height={ih} /></clipPath></defs>
          {curves.map((cv) => (
            <path clipPath={`url(#${curveClip})`} key={cv.key} d={xs.map((v, i) => `${i ? 'L' : 'M'}${x(v)},${y(cv.y(v))}`).join('')} fill="none" stroke={cv.color} strokeWidth={cv.key === 'fit' ? 2 : 1.4} strokeDasharray={cv.dash} />
          ))}</g>} />
      <div className="closeout-table-scroll" role="region" aria-label="Aethalometer fits" tabIndex={0}>
        <table className="census-table" data-export="text">
          <thead><tr><th>BC used</th><th>k</th><th>τ∞ [90 %]</th><th>log-log slope</th><th>rms (log)</th></tr></thead>
          <tbody>{s.fits.map((x) => <tr key={x.key} style={x.key === s.primary ? { fontWeight: 600 } : undefined}>
            <td>{x.label}</td><td>{x.k == null ? 'live' : fmt(x.k, 4)}</td><td>{ci(x.tau_inf, x.lo, x.hi)}</td><td>{f2(x.loglog)}</td><td>{fmt(x.rms_log, 3)}</td></tr>)}</tbody>
        </table>
      </div>
    </ChartFrame>
  )
}

function FtirForest({ d }: { d: EvidenceData }) {
  const [mode, setMode] = useSearchParam<string>('ce-ftir.m', 'plain', ['plain', 'offset'])
  const off = mode === 'offset'
  const cmp = d.ftir.comparisons.find((c) => c.offset === off)!
  const sites = d.ftir.sites.filter((s) => s.informative)
    .map((s) => ({ s, v: off ? s.off_tau_inf : s.tau_inf, lo: off ? s.off_lo : s.lo, hi: off ? s.off_hi : s.hi }))
    .sort((a, b) => (b.v ?? 99) - (a.v ?? 99))
  const blocks: IntervalBlock[] = [
    { key: 'shared', title: 'One ceiling for every informative site (a per site)', rows: [{
      key: 'shared', label: `Shared, ${cmp.sites.length} sites, ${cmp.filters.toLocaleString()} filters`, strong: true,
      tip: [`shared τ∞ ${ci(cmp.shared.tau_inf, cmp.shared.lo, cmp.shared.hi)} (within-site resamples)`, `profile likelihood ${f2(cmp.shared.profile_lo)} to ${f2(cmp.shared.profile_hi)}`],
      marks: [[{ mid: cmp.shared.tau_inf, lo: cmp.shared.lo, hi: cmp.shared.hi, color: INK.text, shape: 'square' }]],
    }] },
    { key: 'sites', title: 'A ceiling per site (filled: a bend beats a line with an offset; hollow: it does not)', rows: sites.map(({ s, v, lo, hi }) => ({
      key: s.code, label: `${s.name.split(',')[0]} (${s.code})`, note: `τ p90 ${f2(s.coverage.p90)}`,
      tip: [`${s.name}, ${s.coverage.n} filters`, `τ∞ ${ci(v, lo, hi)}${off ? `, offset ${fmt(s.off_c, 3)}` : ''}`, `τ: median ${f2(s.coverage.p50)}, 90th percentile ${f2(s.coverage.p90)}, max ${f2(s.coverage.max)}`,
        `correction at its 90th percentile: ${s.factor_p90 == null ? 'past the ceiling' : `×${f2(s.factor_p90)}`} (published curve ×${f2(s.factor_p90_published)})`,
        `volume CV ${Math.round(100 * s.volume_cv)} %, ${Math.round(100 * Math.min(1, s.share_tau_var_from_volume))} % of log τ variance`, `bend ${s.models.bend_identified ? 'separable' : 'not separable'} from an offset`],
      marks: [[{ mid: v, lo, hi, color: s.models.bend_identified ? INK.negative : INK.muted, shape: s.models.bend_identified ? 'dot' as const : 'hollow' as const }]],
    })) },
  ]
  return (
    <ChartFrame id="ce-ftir" source={source('FtirForest')} provenance={runLine(d)}
      title="Against FTIR EC" finding="A ceiling per site, and the one shared ceiling"
      subtitle={`Every SPARTAN site with ${d.settings.min_n} filters whose 90th percentile τ reaches ${d.settings.tau_informative} and whose interval closes. L = FTIR EC × volume; each site keeps its own a (composition differs). 90 % intervals from 500 filter resamples; the reference line is the shared ceiling ${f2(cmp.shared.tau_inf)} [${f2(cmp.shared.lo)}, ${f2(cmp.shared.hi)}], dashed the published ${f2(d.settings.tau_inf_published)}. A site’s ceiling is only as good as its a is constant from clean to dirty days: at most sites the sampled volume barely varies (Addis CV 1.5 %), so loading and composition move together.`}
      controls={<Segmented label="Fit" value={mode} options={['plain', 'offset']} optionLabel={(m) => (m === 'plain' ? 'ceiling' : 'ceiling + offset per site')} onChange={setMode} />}>
      <IntervalStrip blocks={blocks} labelWidth={240} rowHeight={22} noteWidth={78} minPanelWidth={260}
        panels={[{ label: 'ceiling τ∞ (90 % interval)', reference: cmp.shared.tau_inf, domain: [0.4, 5], marker: { value: d.settings.tau_inf_published, label: 'IMPROVE 2.26' }, format: f2 }]} />
      <Note>Heterogeneity of the per-site ceilings: Q {fmt(cmp.heterogeneity.Q, 1)} on {cmp.heterogeneity.df} df (I² {Math.round(100 * cmp.heterogeneity.I2)} %). They differ by far more than their errors, but several are not a loading effect: ceilings under 1 imply HIPS reading under half the truth at τ 0.5 to 0.7, and hollow sites fit as well with a straight line plus an offset.</Note>
    </ChartFrame>
  )
}

function AicTable({ d }: { d: EvidenceData }) {
  return (
    <ChartFrame id="ce-aic" source={source('AicTable')} provenance={runLine(d)} exportable={false}
      title="One ceiling or one per site" finding="Likelihood and AIC against FTIR EC"
      subtitle="Each site keeps its own a and residual spread (and offset, in the second table); only the ceiling is shared, fixed or per site. ΔAIC 0 is the best; 2 or less is a tie. The likelihood ratio compares one fitted ceiling with a ceiling per site.">
      {d.ftir.comparisons.map((c) => (
        <div key={String(c.offset)} style={{ marginBottom: 10 }}>
          <div style={{ fontWeight: 600, margin: '6px 0 2px' }}>{c.offset ? 'With a constant offset per site' : 'No offset'}: {c.sites.length} sites, {c.filters.toLocaleString()} filters; likelihood ratio {fmt(c.lr.stat, 1)} on {c.lr.df} df (p {c.lr.p.toExponential(1)})</div>
          <div className="closeout-table-scroll" role="region" aria-label="AIC comparison" tabIndex={0}>
            <table className="census-table" data-export="text">
              <thead><tr><th>Model</th><th>Parameters</th><th>Log-likelihood</th><th>ΔAIC</th><th>τ∞</th></tr></thead>
              <tbody>{c.aic.map((r) => <tr key={r.key} style={r.delta_aic === 0 ? { fontWeight: 600 } : undefined}>
                <td>{r.label}</td><td>{r.params}</td><td>{fmt(r.loglik, 1)}</td><td>{fmt(r.delta_aic, 1)}</td><td>{r.tau_inf == null ? (r.key === 'per_site' ? 'per site' : '∞') : f2(r.tau_inf)}</td></tr>)}</tbody>
            </table>
          </div>
        </div>
      ))}
    </ChartFrame>
  )
}
