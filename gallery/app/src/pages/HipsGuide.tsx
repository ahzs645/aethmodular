import { useMemo, type ReactNode } from 'react'
import { Segmented, Select } from '@/components/Controls'
import { ScrubField } from '@/components/ScrubField'
import { StepButton } from '@/components/StepButton'
import { Eq, Tex } from '@/components/Tex'
import { fmt, pct, percent } from '@/lib/format'
import { GUIDE_ORDER, GUIDE_RULES, GUIDE_STEPS, RULE_NAMES, TRIAL_CUTS, trialCut, trialReading, type GuideRule, type GuideStep } from '@/lib/hipsGuide'
import { CENTRAL_CEILING, CEILING_RANGE, DEFAULT_PAST_TAU, linearise, noiseGain, underRead } from '@/lib/hipsLinearise'
import { lossAt, orders } from '@/lib/hipsPaper'
import { patchHash, useSearchParam } from '@/lib/url'
import { AgainstHips, Bend, type Ceil, type Linearise } from '@/pages/HipsLinearisePage'
import { Picture } from '@/pages/HipsWarrenPage'
import { Readouts } from '@/pages/hipsLineariseParts'
import './hipsGuide.css'

const T = String.raw

/** A guided reading of the existing meeting charts. Only one figure mounts at a time.
 * The first three steps keep the original IMPROVE fit, even after a sensitivity experiment. */
export function HipsGuide({ step, setStep, switcher, data, ceil, network }: {
  step: GuideStep; setStep: (step: GuideStep) => void; switcher: ReactNode
  data: Linearise; ceil: Ceil; network: (cut: number) => ReactNode
}) {
  const [raw, setCut] = useSearchParam<string>('hn.tau', String(DEFAULT_PAST_TAU))
  const [rule, setRule] = useSearchParam<GuideRule>('hn.adjust', 'all', GUIDE_RULES)
  const cut = trialCut(raw)
  const index = GUIDE_ORDER.indexOf(step)
  const next = GUIDE_ORDER[index + 1]
  const controls = <>
    <span className="control">Flag at τ ≥ <ScrubField label="Flag at optical depth" min={0.1} max={1.5} step={0.01}
      value={cut} width={78} format={v => fmt(v, 2)} onChange={v => setCut(String(+v.toFixed(2)))} /></span>
    {TRIAL_CUTS.map(t => <button className="btn quiet" key={t} type="button" aria-pressed={cut === t} onClick={() => setCut(String(t))}>{fmt(t, 2)}</button>)}
  </>
  const ceiling = <span className="control">Ceiling τ∞ <ScrubField label="Trial ceiling" min={CEILING_RANGE[0]} max={CEILING_RANGE[1]}
    value={ceil.ceiling} width={80} step={0.01} format={v => fmt(v, 2)} onChange={ceil.applyCustom} /></span>
  const adjusting = step === 'equation' || step === 'compare'
  return <div className="hips-guide">
    <nav className="hips-guide-options" aria-label="HIPS walkthrough">
      {switcher}
      <div className="hips-guide-steps">
        <StepButton dir="prev" label="Previous step" disabled={!index} onClick={() => setStep(GUIDE_ORDER[index - 1])} />
        <Select label={`${index + 1} of ${GUIDE_ORDER.length}`} value={step} options={GUIDE_ORDER}
          onChange={v => setStep(v as GuideStep)} optionLabel={v => GUIDE_STEPS[v as GuideStep]} />
        <StepButton dir="next" label="Next step" title={next ? GUIDE_STEPS[next] : 'Last step'} disabled={!next} onClick={() => setStep(next)} />
      </div>
    </nav>
    {(adjusting || step === 'network' || step === 'cutoff' || step === 'light') && <div className="hips-guide-options">
      {step !== 'light' && controls}
      {(adjusting || step === 'light') && <>{ceiling}
        <button className="btn quiet" type="button" onClick={() => ceil.applyCustom(CENTRAL_CEILING)}>Use IMPROVE fit</button></>}
      {adjusting && <Segmented label="Adjustment" value={rule} onChange={setRule} options={GUIDE_RULES} optionLabel={v => RULE_NAMES[v]} />}
    </div>}
    <div className={step === 'report' ? 'hips-guide-report' : 'hips-guide-body'}>
      <div className="hips-guide-copy">
        <h2 aria-live="polite">{headings[step]}</h2>
        {step === 'improve' && <>
          <p>HIPS measures reflected and transmitted light. Optical depth <Tex>{T`\tau`}</Tex> is the unitless reading before scaling by filter area and air volume.</p>
          <p>The horizontal axis measures elemental carbon (EC) mass on the filter. A longer sample can collect more mass even at the same air concentration.</p>
          <p>The blue line extends the low-loading response. The orange fit falls below it. The gold band spans the Addis optical depths.</p>
        </>}
        {step === 'addis' && <>
          <p>The axes keep the same units and scale. The EC measurement changes from thermal-optical reflectance (TOR) in IMPROVE to FTIR in Addis Ababa.</p>
          <p>The Addis points also flatten as loading increases. The offset from the orange curve shows why applying an IMPROVE fit here is a hypothesis.</p>
          <p>These SPARTAN filters have no TOR reference. This comparison cannot establish the accuracy of FTIR EC.</p>
        </>}
        {step === 'cutoff' && <>
          <p>At τ {fmt(cut, 2)}, the fitted response is <strong>{pct(underRead(cut, CENTRAL_CEILING), 1)} below</strong> the linear reference. This uses the original IMPROVE ceiling of {fmt(CENTRAL_CEILING, 2)}.</p>
          <p>Independent of this fit, IMPROVE groups show about 5% lower response by τ 0.26 and 10% by 0.31 relative to light filters.</p>
          <p>Shortfall relative to light filters at τ {fmt(cut, 2)}, using the measured comparisons</p>
          <dl className="hips-guide-loss">{(['prev', 'neigh', 'csn'] as const).map(order => {
            const loss = lossAt(order, cut)
            return <div key={order}><dt>{orders[order]}</dt><dd>{loss == null ? 'Outside data range' : percent(loss, 1)}</dd></div>
          })}</dl>
          <p>Try 0.30 or 0.35 for an earlier quality control (QC) flag. The acceptable shortfall depends on the use.</p>
          <small>4 Dec cutoff analysis. The 90% interval for a 20% shortfall against TOR spans τ 0.37–0.67.</small>
        </>}
        {step === 'network' && <>
          <p>The flag follows each filter. A low site median can hide individual high loadings. Compare Addis with Beijing or Delhi.</p>
          <p>These counts need optical depth only. The later FTIR comparison requires a matched EC measurement too.</p>
          <p>The broader screen fills gaps with public BC estimates. Its original 17-site statistic uses a different test, a site median above a predicted 10% shortfall.</p>
        </>}
        {step === 'light' && <>
          <p>Thin patches pass more light than thick patches block in return. The combined reading can therefore fall below the response of an even deposit with the same mass.</p>
          <p>Increase the uniform optical depth to see the gap grow. This simulation illustrates a possible mechanism. Samplers differ and we have no thickness map for these filters.</p>
        </>}
        {step === 'equation' && <>
          <p>Let <Tex>L</Tex> be TOR EC mass in µg on an IMPROVE filter. At low loading the ratio <Tex>{T`\tau/L`}</Tex> approaches <Tex>a</Tex>, in µg⁻¹.</p>
          <Eq label="Measured optical depth as a function of EC loading">{T`\tau = \frac{a L}{1 + a L / \tau_\infty}`}</Eq>
          <p>Fitting the group medians gives <strong>a = {fmt(data.a_per_ug, 4)} µg⁻¹</strong> and <strong>τ∞ = {fmt(CENTRAL_CEILING, 2)}</strong>. The product aL is unitless. Whether this ceiling transfers to SPARTAN remains open.</p>
          <p>The inverse estimates the optical depth a linear response would give. Only measured τ and the trial ceiling enter it. Each filter keeps its FTIR EC.</p>
        </>}
        {step === 'compare' && <>
          <p><strong>The axes change here.</strong> HIPS-derived BC is now horizontal. FTIR EC stays fixed vertically. Both axes show air concentrations.</p>
          <p>{rule === 'all' ? 'Every filter gets its full inverse. The flag has no effect on this fit.' : rule === 'step' ? 'The full inverse starts at the cutoff, creating a jump there.' : 'Dividing by the factor at the cutoff avoids a jump. This preserves the shortfall already present at the cutoff.'}</p>
          <p>Compare Addis, Delhi, Beijing and Bishoftu. A near-zero intercept can coexist with a slope far from one. Avoid choosing a cutoff just to zero the intercept.</p>
        </>}
        {step === 'report' && <>
          <p><strong>Report FTIR EC as the EC estimate.</strong> The bend against TOR in IMPROVE makes an FTIR calibration issue alone unlikely to explain both datasets. Local EC accuracy still needs an independent check.</p>
          <p><strong>Keep measured HIPS absorption.</strong> Under this trial, flag each filter at τ ≥ {fmt(cut, 2)} for possible low bias. Record the flag separately. Keep any adjustment as an estimate for QC only.</p>
          <p><strong>Review sampling volume.</strong> Shorter collections could reduce high loadings if enough mass remains for FTIR. Different samplers may need different ceilings.</p>
          <p>The gallery leaves source measurements unchanged. The HIPS paper view includes sampler photos, UV–Vis checks and the laboratory soot comparison.</p>
          <button className="btn" type="button" onClick={() => patchHash({ tab: 'hips-loading', xp: 'hips-paper', meeting: null }, { 'hn.guide': null })}>Explore the HIPS paper</button>
        </>}
      </div>
      {(step === 'improve' || step === 'addis' || step === 'cutoff') && <Bend data={data} ceil={ceil} guide={{ step, cut }} />}
      {step === 'network' && <div>{network(cut)}</div>}
      {step === 'light' && <Picture ceil={ceil} />}
      {step === 'equation' && <WorkedExample data={data} ceiling={ceil.ceiling} rule={rule} cut={cut} />}
      {step === 'compare' && <AgainstHips data={data} ceil={ceil} guide={{ cut, rule }} />}
    </div>
  </div>
}

const headings: Record<GuideStep, string> = {
  improve: 'HIPS rises more slowly at high mass loading',
  addis: 'Does the same pattern appear in Addis?',
  cutoff: 'Where should a filter get flagged?',
  network: 'Which filters reach the cutoff?',
  light: 'Why could the same mass look lighter?',
  equation: 'What changes in the correction?',
  compare: 'How does the fit change?',
  report: 'What should SPARTAN report?',
}

function WorkedExample({ data, ceiling, rule, cut }: { data: Linearise; ceiling: number; rule: GuideRule; cut: number }) {
  const pairs = useMemo(() => data.filters.filter(f => f.ftir != null && f.volume_known).sort((a, b) => a.tau - b.tau), [data.filters])
  const labels = useMemo(() => new Map(pairs.map(f => [f.id, `${f.id} · τ ${fmt(f.tau, 3)}`])), [pairs])
  const [id, setId] = useSearchParam<string>('hn.example', '')
  const f = pairs.find(row => row.id === id) ?? pairs[Math.floor(pairs.length / 2)]
  if (!f) return <p>No matched Addis filters remain in this selection.</p>
  const { factor, full, adjusted, flagged } = trialReading(f.tau, ceiling, rule, cut)
  const fabs = f.hips_bc * data.mac
  return <div className="hips-guide-example">
    <Eq label="Corrected optical depth equals measured optical depth divided by one minus measured optical depth over the ceiling">{T`\tau_{\rm corrected}=\frac{\tau}{1-\tau/\tau_\infty}\quad(\tau<\tau_\infty)`}</Eq>
    <Select label="Addis filter" value={f.id} options={pairs.map(r => r.id)} onChange={setId}
      optionLabel={v => labels.get(v) ?? v} />
    <p>Recover τ from Fabs ({fmt(fabs, 2)} Mm⁻¹) and volume V ({fmt(f.volume_m3, 3)} m³). The assumed deposit area S is {fmt(data.deposit_area_cm2, 2)} cm². The 100 converts units.</p>
    <Eq>{T`\tau=\frac{F_{\rm abs} V}{100 S}=${fmt(f.tau, 3)}`}</Eq>
    {Number.isFinite(full) ? <>
      <Eq>{T`\tau_{\rm corrected}=\frac{${fmt(f.tau, 5)}}{1-${fmt(f.tau, 5)}/${fmt(ceiling, 4)}}\approx${fmt(linearise(f.tau, ceiling), 3)}`}</Eq>
      <p>The full multiplier is {fmt(full, 2)}×. A small absolute error in τ grows by about {fmt(noiseGain(f.tau, ceiling), 1)}× under this inverse.</p>
      {rule === 'excess' && <Eq label="Continuous adjustment above cutoff">{T`\tau_{\rm QC}=\tau\,\frac{1-c/\tau_\infty}{1-\tau/\tau_\infty}\quad(\tau\ge c)`}</Eq>}
      {rule !== 'all' && <p>Below c = {fmt(cut, 2)} keep the measurement. At or above c, {rule === 'step' ? 'apply the full multiplier.' : 'divide the full multiplier by its value at c.'}</p>}
    </> : <p role="status">This filter reaches or exceeds the trial ceiling. The inverse has no finite estimate. Keep the original reading and review the flag.</p>}
    <Readouts items={[
      { label: 'QC flag', value: flagged ? 'Review' : 'Below cut' },
      { label: 'Applied factor', value: Number.isFinite(factor) ? `${fmt(factor, 2)}×` : '—' },
      { label: 'Trial τ', value: fmt(adjusted, 3) },
      { label: 'FTIR EC, unchanged', value: `${fmt(f.ftir, 2)} µg/m³` },
    ]} />
  </div>
}
