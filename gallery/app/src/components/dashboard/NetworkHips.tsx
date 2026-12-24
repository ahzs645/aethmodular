import { useEffect, useRef } from 'react'
import { Segmented } from '@/components/Controls'
import { HipsCutField } from '@/components/SubsetBar'
import { CENTRAL_CEILING, curveFactor, curveLabel, HIPS_SCOPES, type HipsScope } from '@/lib/hipsLinearise'
import { useHipsView, viewCurve } from '@/lib/plotUse'
import { f2 } from '@/lib/format'
import type { DashFilters } from './DashHeader'

type Mode = 'measured' | HipsScope
const MODES: Mode[] = ['measured', 'past', 'all']
const labels = { measured: 'Measured', past: 'From τ', all: 'All filters' }

/** Shortcuts to Plot → HIPS. The curve, cut and scope all belong to App, even inside a map tile. */
export function NetworkHips({ filters }: { filters: DashFilters }) {
  const view = useHipsView(false)
  const curve = viewCurve(view)
  const { onHips, onHipsScope } = filters.actions
  const lastCeiling = useRef(CENTRAL_CEILING)
  useEffect(() => { if (view.ceiling != null) lastCeiling.current = view.ceiling }, [view.ceiling])
  const mode: Mode = curve ? view.scope : 'measured'
  const pick = (m: Mode) => {
    if (m === 'measured') return onHips?.(null)
    onHipsScope?.(m)
    onHips?.(view.ceiling ?? lastCeiling.current)
  }
  const step = curve && mode === 'past' ? curveFactor(view.cut, curve) : null
  return <div className="network-hips" role="group" aria-label="HIPS linearisation">
    <div className="network-hips-mode">
      <strong>HIPS</strong>
      <Segmented value={mode} options={MODES.includes(mode) ? MODES : [...MODES, mode]} onChange={pick}
        optionLabel={m => m === 'expected' || m === 'seen' ? HIPS_SCOPES.find(s => s.key === m)!.label : labels[m]}
        optionTitle={m => m === 'measured' ? 'Use HIPS without loading correction'
          : m === 'past' ? 'Linearise filters at or above the chosen optical depth. Keep lighter filters as measured.'
          : m === 'all' ? 'Linearise each HIPS filter using its own optical depth' : 'Site rule selected in Plot'} />
      {mode === 'past' && <HipsCutField cut={view.cut} setCut={filters.setHipsCutText} />}
    </div>
    {curve ?
      <span className="network-hips-model" title="Change the model and its parameters in Plot → HIPS">
        {curveLabel(curve)}
        {step !== null && (Number.isFinite(step) ? ` · ×${f2(step)} at cutoff` : ' · cutoff at or above ceiling')}
      </span>
      : <span className="network-hips-model">Linearise HIPS by filter optical depth. Choose the model in Plot.</span>}
  </div>
}
