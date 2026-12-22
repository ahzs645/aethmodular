import { ChartFrame } from '@/components/ChartFrame'
import { ComparisonMatrix } from '@/components/ComparisonMatrix'
import { fmt } from '@/lib/format'

const percent = (v: number) => fmt(v, 1) + ' %'

// deliverables/ftir_group_2026-08-27/build_output_figures.py · fig_winner_stability
const winners = [
  { label: 'Low OC/EC 440', detail: 'AIRSpec · k = 5', rates: [62.5, 63] },
  { label: 'Analog 440', detail: 'Corrected selection · 2nd derivative · k = 15', rates: [37.5, 31.5] },
  { label: 'Analog 530', detail: 'Corrected selection · 2nd derivative · k = 12', rates: [0, 5.5] },
]
export function ModelStability() {
  const columns = ['Target filters', 'Source sites']
  return <ChartFrame id="model-stability" title="How often did the same calibration win?"
    source="Stability.tsx › ModelStability" provenance="27 Aug 2026 · FTIR group slide 23 · frozen finalist comparison"
    subtitle="The historical experiment resampled target filters or refitted after resampling IMPROVE sites. Each column gives the percentage of draws won. The models and settings are fixed to the August experiment. They differ from the selectable configurations in the site comparison.">
    <p className="experiment-note">Aug 27 · fixed finalists. Low OC/EC 440 won about three in five draws under both tests.</p>
    <ComparisonMatrix name="model-stability" rows={winners.map(w => w.label)} columns={columns}
      rowLabel="Finalist" columnLabel="Resampled" max={100} format={percent} legend="Draws won (%)"
      cell={(i, j) => ({ value: winners[i].rates[j], tip: [winners[i].label, winners[i].detail, columns[j] + ' · ' + percent(winners[i].rates[j])] })} />
  </ChartFrame>
}
