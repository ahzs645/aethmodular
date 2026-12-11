import { useState } from 'react'
import { Segmented } from './Controls'
import { ScrubField } from './ScrubField'
import { Tex } from './Tex'
import { correction, IMPROVE_CEILINGS, linearise, USE_UP_TO } from '@/lib/hipsLinearise'
import { hipsResponse } from '@/lib/hipsEquations'

export type FigureEquation = 'rank-correlation' | 'hips-shares' | 'hips-volume'
const T = String.raw
type Step = [string, string, string, string]

function rankSteps(mode: string): Step[] {
  const weather = mode.toLowerCase().includes('weather')
  const monthly = mode.toLowerCase().includes('month')
  const pooled = !monthly && !weather && mode !== 'Within season and year'
  const groups = monthly ? 'calendar month and year' : 'season and sampling year'
  const controls = weather ? ' Also regress out the ranks of mixing height, rain, humidity, wind speed and temperature.' : ''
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
      'The chart counts qualifying filters in each season or across the full sample. The 20% tolerance is a proposed quality rule.',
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

export default function FigureEquations({ kind, settings }: { kind: FigureEquation; settings: Record<string, string> }) {
  const [view, change] = useState('Equations')
  const [tau, setTau] = useState(0.95)
  const rank = kind === 'rank-correlation', replay = kind === 'hips-volume'
  const steps = rank ? rankSteps(settings.mode ?? 'Pooled') : loadingSteps(replay)
  const ceiling = IMPROVE_CEILINGS.find(c => c.tau_inf.toFixed(2) === settings.ceiling?.split(' ')[0])?.tau_inf
  const volume = settings.volume === 'As sampled' ? 7.2 : parseFloat(settings.volume)
  const context = [settings.outcome, settings.calendar, settings.mode, settings.cohort, settings.volume, settings.ceiling].filter(Boolean)
  return <>
    <div className="eq-context">{context.join(' · ')}</div>
    <div className="eq-options"><Segmented label="View" value={view} options={['Equations', 'Unit flow']} onChange={change} /></div>
    <div className="eq-steps">
      {steps.map(([label, tex, text, flow], i) => <div className="eq-step" key={label}>
        <strong>{i + 1} · {label}</strong>
        <div className="eq-math"><Tex display>{tex}</Tex></div>
        <div className="eq-step-explain">{text}</div>
        {view === 'Unit flow' && <div className="eq-result">{flow}</div>}
      </div>)}
    </div>
    {ceiling != null && <div className="eq-inputs">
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
  return <strong>Example at 7.2 m³ → {volume} m³ · τ′ {projected.toFixed(3)} · loss {(100 * loss).toFixed(1)}% · {loss <= USE_UP_TO ? 'meets' : 'exceeds'} the limit</strong>
}
