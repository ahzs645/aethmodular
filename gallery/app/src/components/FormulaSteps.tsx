import type { Formula, FormulaDag } from '@/lib/formulaDag'
import { quotientUnit } from '@/lib/formulaUnits'
import { formulaText } from '@/lib/formulaViews'
import { ScrubField } from './ScrubField'
import { Tex } from './Tex'

/** Both views read the very same values and functions as the connected graph. */
export function FormulaSteps({ dag, now, formulas, units, edit }: {
  dag: FormulaDag
  now: Record<string, number>
  formulas: Formula[]
  units: boolean
  edit: (patch: Record<string, number>) => void
}) {
  const used = new Set(formulas.flatMap(f => f.inputs))
  const parameters = Object.entries(dag.state.parameters).filter(([key]) => used.has(key))
  const { outputs } = dag.compute(now)
  const dim = (key: string) => {
    const unit = dag.units[key]
    const ratio = quotientUnit(unit)
    return ratio ? <Tex>{ratio}</Tex> : unit === '1' ? 'unitless' : unit
  }
  const value = (key: string) => {
    const item = dag.state.parameters[key] ?? dag.state.formulas.find(f => f.name === key)
    const n = key in now ? now[key] : outputs[key]
    if (n == null || !Number.isFinite(n)) return '—'
    const digits = item?.digits ?? 3
    return n !== 0 && Math.abs(n) < 0.5 * 10 ** -digits ? n.toExponential(2) : n.toFixed(digits)
  }
  return <>
    <div className="eq-inputs">
      {parameters.map(([key, p]) => <div className="eq-input" key={key}>
        <span><Tex>{p.symbol}</Tex> {p.label}</span>
        <ScrubField label={p.label} min={p.min_value} max={p.max_value} value={now[key] ?? p.value}
          step={p.step} width={92} format={v => v.toFixed(p.digits)} onChange={v => edit({ [key]: v })} />
      </div>)}
      <button className="btn quiet" type="button" onClick={() => edit(Object.fromEntries(parameters.map(([key, p]) => [key, p.value])))}>Reset inputs</button>
    </div>
    <div className={units ? 'eq-steps unit-steps' : 'eq-steps'}>
      {formulas.map(f => {
        const step = dag.steps[f.name]
        return <div className="eq-step" key={f.name} data-equation={f.name}>
          <div className="eq-step-label">{f.label}</div>
          {units && <div className="eq-flow">
            {step.args.map(k => <span key={k}><Tex>{dag.state.parameters[k]?.symbol ?? dag.state.formulas.find(a => a.name === k)?.symbol ?? k}</Tex> {value(k)} <small>{dim(k)}</small></span>)}
            <b aria-label="yields">→</b>
            <strong><Tex>{f.symbol}</Tex> {value(f.name)} <small>{dim(f.name)}</small></strong>
          </div>}
          <div className="eq-math"><Tex display>{formulaText(dag, f)}</Tex></div>
          {units ? <div className="eq-step-explain">{step.flow}</div>
            : <div className="eq-result"><Tex>{f.symbol}</Tex> = {value(f.name)} {dim(f.name)}</div>}
          {outputs[f.name] == null && <div className="eq-limit">{step.limit ?? 'An input is outside the range of this equation.'}</div>}
        </div>
      })}
    </div>
  </>
}
