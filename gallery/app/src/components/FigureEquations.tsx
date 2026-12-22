import { useState } from 'react'
import { Segmented } from './Controls'
import { ScrubField } from './ScrubField'
import { Tex } from './Tex'
import { correction, IMPROVE_CEILINGS, linearise, USE_UP_TO } from '@/lib/hipsLinearise'
import { hipsResponse } from '@/lib/hipsEquations'

export type FigureEquation = 'rank-correlation' | 'hips-shares' | 'hips-volume' | 'volume-limit' | 'held-loading' | 'site-gap'
const T = String.raw
type Step = [string, string, string, string]

function rankSteps(mode: string): Step[] {
  const mass = mode.includes('PM₂.₅')
  const within = mode.startsWith('Add weather') || mode === 'Month + loading'
  const weather = mode.toLowerCase().includes('weather') || mass
  const monthly = within || mass || mode.toLowerCase().includes('month')
  const pooled = !monthly && !weather && mode !== 'Within season and year'
  const groups = monthly ? 'calendar month and year' : 'season and sampling year'
  const controls = (within ? ' Include aethalometer loading rank.' : '') + (weather ? ' Also regress out the ranks of mixing height, rain, humidity, wind speed and temperature.' : '')
    + (mass ? ' Include PM₂.₅ rank.' : '') + (mode.includes('volume') ? ' Include sampled volume rank.' : '')
  return [
    ['Rank each variable', T`R_i=\mathrm{rank}(X_i),\quad S_i=\mathrm{rank}(Y_i)`,
      'Rank each set of paired filters separately. Ties get their average rank. A season-specific comparison ranks filters within that season.',
      'The two measurements can have different units. Ranking turns each of them into a unitless position.'],
    ['Remove the selected effects', pooled ? T`u_i=R_i-\bar R,\quad v_i=S_i-\bar S` : T`u_i=R_i-\widehat R_i,\quad v_i=S_i-\widehat S_i`,
      pooled ? 'Subtract the mean rank from each rank. No calendar or weather adjustment.' : 'Fit ranks by ' + groups + ' and subtract each fitted value.' + controls,
      'Subtracting a fitted rank leaves a unitless residual. The final comparison needs variation in both sets of residual ranks.'],
    ['Correlate the residuals', T`\rho=\frac{\sum_i u_i v_i}{\sqrt{\sum_i u_i^2\,\sum_i v_i^2}}`,
      'A negative value means higher ranks in one variable tend to pair with lower ranks in the other. A correlation alone cannot separate sources or establish a weather effect.',
      'The scale cancels. The coefficient ranges from −1 to 1 and is undefined if either residual has zero variation.'],
  ]
}

function loadingSteps(volume: boolean): Step[] {
  const first: Step = ['Invert the loading response', T`k=\frac{1}{1-\tau/\tau_\infty},\qquad x=k\tau`,
    'The measured depth τ must be below the assumed ceiling τ∞. The inverse gives the equivalent linear depth x for each filter.',
    'τ and τ∞ are unitless. The multiplier k and resulting x are also unitless.']
  return volume ? [first,
    ['Replay the same air', T`x'=x\frac{V'}{V},\qquad \tau'=\frac{x'}{1+x'/\tau_\infty}`,
      'Scale linear depth by the new volume divided by the sampled volume, then apply the response curve again. Hold the air and filter geometry fixed.',
      'm³ ÷ m³ cancels. Both optical depths stay unitless.'],
    ['Count filters below the loss limit', T`u'=\frac{\tau'}{\tau_\infty},\qquad p=\frac{\#\{i:u'_i\le 0.20\}}{n}`,
      'The chart counts qualifying filters in each season or across the full sample. The 20 % tolerance is a proposed quality rule.',
      'Depth ÷ depth and count ÷ count are fractions. Multiply each by 100 to report a percentage.'],
  ] : [first,
    ['Divide by particle mass on each filter', T`s_{\rm EC}=\frac{\rm EC}{\rm PM_{2.5}},\quad b_{\rm adj}=\frac{k F_{\rm abs}}{\rm PM_{2.5}}`,
      'OC uses the same denominator as EC. Reported absorption uses k = 1. Only the adjusted HIPS ratio uses the loading correction.',
      'µg/m³ ÷ µg/m³ gives a mass fraction. Mm⁻¹ ÷ (µg/m³) gives m²/g, an absorption per mass.'],
    ['Compare seasonal medians', T`\Delta=100\left(\frac{\mathrm{median}_{s}(r)}{\mathrm{median}_{\rm Bega}(r)}-1\right)`,
      'Take the median of individual filter ratios r for each season s. Use the same metric and cohort for Bega.',
      'Like units cancel. The result is a relative percentage change.'],
  ]
}

function checkSteps(kind: FigureEquation, mode: string): Step[] {
  if (kind === 'rank-correlation') return rankSteps(mode)
  if (kind === 'held-loading') return [
    ['Choose the depth transformation', T`x=\tau \quad\text{or}\quad x=\frac{\tau}{1-\tau/\tau_\infty}`,
      'The first choice leaves depth unchanged. A finite ceiling uses the second expression only below the ceiling. White uses the alternative two-zone inverse below.',
      'Measured, linear and ceiling depths are dimensionless.'],
    ['White two-zone alternative', T`e^{-\tau}=h e^{-10x/w}+(1-h)e^{-x/w},\quad w=1+9h`,
      'Solve for x numerically with the IMPROVE screen fraction h = 0.638. This alternative has no finite ceiling.',
      'The exponents and the two area fractions are dimensionless.'],
    ['Fit a scale outside the held month', T`L_i=C_iV_i,\quad \widehat L_i=x_i\,\mathrm{median}_{j\notin m}^{\,\log}(L_j/x_j)`,
      'For each site and response, take the exponential of the median log ratio on all other months. Multiply by the test depth x. C is matched aethalometer BC.',
      'µg/m³ × m³ gives µg. The scale is µg per unit depth. Multiplying by depth gives predicted µg.'],
    ['Measure disagreement', T`e_i=\ln(\widehat L_i/L_i),\quad G=100\,[\exp(S(|e|))-1]`,
      'S is the median, mean or 90th percentile. Signed error uses the individual e without taking its absolute value. Gain averages absolute log error before correction minus after.',
      'Ratios of loadings cancel units. G and signed error are percentages. Gain stays in natural log units.'],
  ]
  if (kind === 'site-gap') return [
    ['Summarize composition', T`s_j=100\,\mathrm{median}_{i\in j}(C_i/\mathrm{PM}_{2.5,i})`,
      'Use the median of individual filter shares for each site j. Skip missing measurements separately for each species.',
      'Each concentration is in µg/m³. Their ratio is a mass fraction, multiplied by 100 for percent.'],
    ['Measure the departure', T`d_j=b_j-b_{\mathrm{pred},j}`,
      'Subtract the loading model prediction from the published network HIPS versus FTIR EC exponent. A negative gap indicates more curvature than predicted. The adjusted comparison removes the linear association with median depth rank from both sets of ranks before correlating them.',
      'The difference of two exponents is unitless. Site rank correlations are unitless as well.'],
    ['Omit each site', T`g_j=|d_j-\bar d_{-j}|-|d_j-(a_{-j}+c_{-j}s_j)|`,
      'Fit an unweighted least-squares line using only the other sites. A positive gain favours the chemical share over a prediction from their mean. Recalculate the rank correlation after each omission too.',
      'The slope is in exponent units per percentage point. Both errors and their difference are in exponent units.'],
  ]
  if (kind === 'volume-limit') return [...loadingSteps(true),
    ['Solve for the largest volume', T`V_{\max}=V\,\frac{0.20\,\tau_\infty}{(1-0.20)\,x}`,
      'Sort the per-filter limits from largest to smallest. For desired coverage p take the limit at position ceil(p × n), counting from one. Round down to hundredths.',
      'The depth ratio is unitless. Multiplying by the actual volume gives a limit in m³.'],
  ]
  return loadingSteps(kind === 'hips-volume')
}

export function EquationSteps({ context, steps }: { context: string; steps: Step[] }) {
  const [view, change] = useState('Equations')
  return <>
    <div className="eq-context">{context}</div>
    <div className="eq-options"><Segmented label="View" value={view} options={['Equations', 'Unit flow']} onChange={change} /></div>
    <div className="eq-steps">
      {steps.map(([label, tex, text, flow], i) => <div className="eq-step" key={label}>
        <strong>{i + 1} · {label}</strong>
        <div className="eq-math"><Tex display>{tex}</Tex></div>
        <div className="eq-step-explain">{text}</div>
        {view === 'Unit flow' && <div className="eq-result">{flow}</div>}
      </div>)}
    </div>
  </>
}

export default function FigureEquations({ kind, settings }: { kind: FigureEquation; settings: Record<string, string> }) {
  const [tau, setTau] = useState(0.95)
  const replay = kind === 'hips-volume'
  const steps = checkSteps(kind, settings.mode ?? 'Pooled')
  const ceiling = IMPROVE_CEILINGS.find(c => c.tau_inf.toFixed(2) === settings.ceiling?.split(' ')[0])?.tau_inf
  const volume = settings.volume === 'As sampled' ? 7.2 : parseFloat(settings.volume)
  const context = [settings.outcome, settings.calendar, settings.mode, settings.cohort, settings.city, settings.model, settings.measure, settings.group, settings.factor, settings.target, settings.volume, settings.ceiling].filter(Boolean)
  return <>
    <EquationSteps context={context.join(' · ')} steps={steps} />
    {ceiling != null && kind !== 'volume-limit' && <div className="eq-inputs">
      <div className="eq-input"><span>Example measured τ</span><ScrubField label="Example measured τ" min={0} max={3} value={tau} width={108} step={0.01}
        format={v => v.toFixed(2)} onChange={setTau} /></div>
      <div className="eq-input">Ceiling {ceiling}
        {tau >= ceiling ? <strong className="eq-limit">No finite correction at or above the ceiling.</strong>
          : replay ? <Replay tau={tau} ceiling={ceiling} volume={volume} />
          : <strong>Absorption multiplier ×{correction(tau, ceiling).toFixed(3)}</strong>}
      </div>
    </div>}
  </>
}

function Replay({ tau, ceiling, volume }: { tau: number; ceiling: number; volume: number }) {
  const projected = hipsResponse(linearise(tau, ceiling) * volume / 7.2, ceiling)
  const loss = projected / ceiling
  return <strong>Example at 7.2 m³ → {volume} m³ · τ′ {projected.toFixed(3)} · loss {(100 * loss).toFixed(1)} % · {loss <= USE_UP_TO ? 'meets' : 'exceeds'} the limit</strong>
}
