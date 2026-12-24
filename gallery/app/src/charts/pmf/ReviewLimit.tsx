import { Segmented, Toggle } from '@/components/Controls'
import { ScrubField } from '@/components/ScrubField'
import { useFixedPmf } from '@/lib/fixedPmfSession'
import { pct } from '@/lib/format'

export function ReviewLimit() {
  const { run, mode, rule, setRule, percent, setCustom, limit } = useFixedPmf()
  if (!run) return null
  const linked = rule === 'Own limit'
  return <>
    {linked ? <span className="frame-readout">Review limit · {pct(limit, 2)}</span> :
      <Segmented label="Review limit" value={rule} options={['Reference', 'Alternative', 'Custom'] as const} onChange={setRule}
        title="Flags only. The fitted amounts stay the same."
        optionLabel={v => v === 'Custom' ? v : (v === 'Reference' ? v : run.alternative) + ' ' + pct(run.weights[Number(v === 'Alternative')].limit, 2)} />}
    {rule === 'Custom' && <ScrubField label="Residual limit" unit="%" min={0} max={100} step={0.1}
      value={percent} onChange={v => setCustom(String(v))} />}
    <Toggle label="Follow weights" checked={linked} title="Use the cutoff calibrated for the selected weighting"
      onChange={on => setRule(on ? 'Own limit' : mode ? 'Alternative' : 'Reference')} />
  </>
}
