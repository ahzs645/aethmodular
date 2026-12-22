import { useState, type ComponentProps } from 'react'
import { correction, linearise, USE_UP_TO, SHAPE_ONLY_FROM } from '@/lib/hipsLinearise'
import { FormulaGraph } from './FormulaGraph'
import { ScrubField } from './ScrubField'
import { Tex } from './Tex'

const T = String.raw

/** Put the inverse next to the model. A calibration mass is never required to correct a measured depth. */
export function HipsFormulaGraph(props: Omit<ComponentProps<typeof FormulaGraph>, 'overview'>) {
  const [example, setExample] = useState(0.45)
  const { dag } = props
  return <FormulaGraph {...props} overview={{ label: 'Correction', render: (values, edit) => {
    const { outputs } = dag.compute(values)
    const ceiling = values.tinf
    const bound = dag.state.parameters.tinf
    const measured = 'fabs' in values
    const tau = measured ? outputs.tau! : example
    const k = correction(tau, ceiling)
    const valid = Number.isFinite(k)
    const pct = (v: number) => (100 * v).toFixed(1) + ' %'
    return <>
      <div className="eq-inputs">
        {measured
          ? <div className="eq-input"><span>Measured τ from this filter</span><strong>{tau.toFixed(4)}</strong></div>
          : <div className="eq-input"><span>Example measured τ</span>
            <ScrubField label="Example measured τ" min={0} max={4} value={example} width={110} step={0.01}
              format={v => v.toFixed(3)} onChange={setExample} /></div>}
        <div className="eq-input"><span>Assumed ceiling τ∞</span>
          <ScrubField label="Assumed ceiling τ∞" min={bound.min_value} max={bound.max_value} value={ceiling}
            width={110} step={bound.step} format={v => v.toFixed(4)} onChange={v => edit({ tinf: v })} /></div>
        <button className="btn quiet" type="button" onClick={() => { setExample(0.45); edit({ tinf: props.values?.tinf ?? bound.value }) }}>Reset example</button>
      </div>
      <div className="eq-steps">
        <div className="eq-step">
          <strong>1 · Correct the measured optical depth</strong>
          <div className="eq-math"><Tex display>{T`\tau_{\mathrm{corr}} = \frac{\tau}{1-\tau/\tau_\infty}`}</Tex></div>
          <div className="eq-step-explain">Both depths are unitless. The ceiling describes the fitted response as loading increases. Use it only where the model is supported.</div>
          {valid ? <div className="eq-result">
            <div className="eq-math"><Tex display>{T`\frac{${tau.toFixed(4)}}{1-${tau.toFixed(4)}/${ceiling.toFixed(4)}} \approx ${linearise(tau, ceiling).toFixed(4)}`}</Tex></div>
            Loss relative to the corrected value {pct(tau / ceiling)} · increase relative to the measurement {pct(k - 1)}
          </div> : <strong className="eq-limit">τ ≥ τ∞. No finite positive correction exists.</strong>}
        </div>
        <div className="eq-step">
          <strong>2 · Apply the same factor to HIPS absorption</strong>
          <div className="eq-math"><Tex display>{T`k = \frac{1}{1-\tau/\tau_\infty},\quad F_{\rm corr} = k F_{\rm abs}`}</Tex></div>
          <div className="eq-step-explain">The multiplier is unitless. Absorption stays in Mm⁻¹. At fixed MAC, HIPS BC in µg/m³ scales by the same factor. FTIR EC stays unchanged.</div>
          {valid && <div className="eq-result">k ≈ {k.toFixed(4)}{measured && <> · HIPS BC {outputs.bc?.toFixed(3)} → {outputs.bclin?.toFixed(3)} µg/m³</>}</div>}
        </div>
        <div className="eq-step">
          <strong>Where the measurement comes from</strong>
          <div className="eq-math"><Tex display>{T`\tau = \frac{F_{\rm abs}\,V}{100\,A}`}</Tex></div>
          <div className="eq-step-explain">Use Fabs in Mm⁻¹, sampled volume V in m³ and deposit area A in cm². The 100 converts the units. No EC or MAC is needed when Fabs is available.</div>
          {measured && <div className="eq-result">{values.fabs.toFixed(4)} × {values.vol.toFixed(4)} ÷ (100 × {values.area}) ≈ {tau.toFixed(4)}</div>}
        </div>
        <div className="eq-step">
          <strong>How the calibration runs forward</strong>
          <div className="eq-math"><Tex display>{T`x=aL,\qquad \tau_{\rm model}=\frac{x}{1+x/\tau_\infty}`}</Tex></div>
          <div className="eq-step-explain">L is TOR EC mass on a filter (µg). The initial slope a is the change in τ per µg near zero loading. Their product x is the unitless optical depth expected for a linear response. Fitting the curve estimates the ceiling.</div>
          {!measured && <div className="eq-result">Calibration example · {outputs.a?.toFixed(5)} µg⁻¹ × {values.mec} µg ≈ {outputs.x?.toFixed(3)} → predicted τ {outputs.tau?.toFixed(3)}</div>}
        </div>
      </div>
      <p className="eq-hint">The gallery’s {pct(USE_UP_TO)} and {pct(SHAPE_ONLY_FROM)} loss flags occur at τ = {(USE_UP_TO * ceiling).toFixed(3)} and {(SHAPE_ONLY_FROM * ceiling).toFixed(3)} for this ceiling. These are quality-control choices. Uncertainty grows rapidly near τ∞. Transferring an IMPROVE fit to SPARTAN requires validation.</p>
    </>
  } }} />
}
