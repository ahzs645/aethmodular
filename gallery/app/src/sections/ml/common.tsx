/**
 * What the ML pages share. Their exports have the Research pages' shape (gallery/data/export_research_spectral.py
 * Page, written by gallery/data/export_ml.py to public/data/ml/), so the Research helpers draw their intro,
 * provenance and missing-table list.
 */
import { useExport } from '@/lib/data'
import { Waiting, type SpectralExport } from '../research/pages/spectralCommon'

export { PageIntro, provenance, rows } from '../research/pages/spectralCommon'
export const ML_EXPORTER = 'gallery/data/export_ml.py'

/** Each ML page's export, spelled out: `aeth gallery check` (gallery/data/rebuild.py section_markers) looks for these
 * paths in a public build, so a template string would leave the private section unchecked. */
const ML_FILES = {
  charcoal: 'ml/charcoal.json',
  components: 'ml/components.json',
  decision: 'ml/decision.json',
  june: 'ml/june.json',
  ksweep: 'ml/ksweep.json',
  'model-form': 'ml/model-form.json',
  protocols: 'ml/protocols.json',
  residual: 'ml/residual.json',
  targets: 'ml/targets.json',
} as const

/** one ML page's export (public/data/ml/<key>.json) */
export const useMl = (key: keyof typeof ML_FILES) =>
  useExport<SpectralExport>(ML_FILES[key], (d) => (d.schema_version === 1 ? null : 'unsupported data version'))

/** an ML page's loading and error panel (spectralCommon Waiting, i.e. components/ExportState, with export_ml.py) */
export function MlWaiting({ error, what }: { error?: string; what?: string }) {
  return <Waiting error={error} what={what} exporter={ML_EXPORTER} />
}
