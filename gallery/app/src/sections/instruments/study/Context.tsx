import { useMemo } from 'react'
import { Figure } from '@/components/Figure'
import { hoursLabel, localRangeLabel, STUDY_PROVENANCE, StudyLoading, useAddisStudy } from './data'

/** Published table entries only: no synthetic Central or full-period Jacros observations. */
export function AddisStudyBenchmarks() {
  const { data, error } = useAddisStudy()
  const rows = useMemo(() => data ? [data.paper.reported.central, data.paper.reported.jacros].map((site) => ({
    site: site.label, mean: site.bc_mean_ug_m3, sd: site.bc_sd_ug_m3, max: site.bc_max_ug_m3, completeness: site.completeness_percent,
  })) : [], [data])
  if (!data) return <StudyLoading id="aeth-addis-study-benchmarks" title="Published study benchmarks" error={error} />
  return <Figure kind="table" id="aeth-addis-study-benchmarks" title="Published study benchmarks" data={rows}
    provenance={STUDY_PROVENANCE}
    columns={[
      { key: 'site', label: 'Paper site', format: 'text' },
      { key: 'mean', label: 'Mean BC (µg/m³)', format: 'f2' },
      { key: 'sd', label: 'SD (µg/m³)', format: 'f2' },
      { key: 'max', label: 'Maximum (µg/m³)', format: 'f2' },
      { key: 'completeness', label: 'Reported completeness (%)', format: 'f2' },
    ]} />
}

export function AddisStudyReadiness() {
  const { data, error } = useAddisStudy()
  const rows = useMemo(() => data ? [
    { item: 'Jacros hourly IR BC', status: 'Available · partial record', detail: `${hoursLabel(data.coverage.valid_hours)} valid hours from ${data.deployment.serial}; ${localRangeLabel(data.source.first_local, data.source.end_local_exclusive)}.` },
    { item: 'Named study-comparison workflow', status: 'Implemented · ready for hourly inputs', detail: 'Checks deployment identity and unique UTC hours, then reports named-calendar coverage and BC summaries. Central–Jacros comparisons use their common valid hours when both identified records are supplied.' },
    { item: 'Central observed series', status: 'Pending', detail: data.capabilities.central.reason },
    { item: 'Central–Jacros common hours', status: 'Pending', detail: 'Requires a separately identified Central deployment. ETAD and ETAD-JACROS are overlapping records from the same Jacros instrument.' },
    { item: 'Two-source optical calculation', status: 'Implemented · awaiting optical inputs', detail: 'Uses explicit wavelengths and signal basis for nonlinear mixing, preserving unbounded fractions and invalid/clipping flags. Outputs are long-wavelength optical fractions; a BC mass partition also requires a declared common reference MAC.' },
    { item: 'Local source fractions', status: 'Pending', detail: data.capabilities.source_fractions.reason },
    { item: 'Supplied presentation and archive', status: data.source_review ? 'Reviewed · visible on this page' : 'Pending export', detail: 'The supplied EC/BC deck and JPL archive have attributed method notes, historical fit summaries, a discrete archived source-sensitivity table and analytical loading curves. None is substituted for current hourly observations.' },
    { item: 'Exact paper reproduction', status: 'Pending', detail: 'The complete deployment records, supporting-information QC and source-model settings, and exact climatology exclusion windows are still needed.' },
    { item: 'Independent validation', status: 'Not established', detail: 'Overlapping Jacros observations provide descriptive context, not an independent validation dataset.' },
  ] : [], [data])
  if (!data) return <StudyLoading id="aeth-addis-study-readiness" title="What is available and what is pending" error={error} />
  return <Figure kind="table" id="aeth-addis-study-readiness" title="What is available and what is pending" data={rows}
    provenance={STUDY_PROVENANCE}
    columns={[{ key: 'item', label: 'Comparison', format: 'text' }, { key: 'status', label: 'Status', format: 'text' }, { key: 'detail', label: 'Basis', format: 'text' }]}
    noteAlways note="The observational views use a saved hourly export. The source-material views retain historical summaries and analytical illustrations with their own labels. Current source fractions require paired optical inputs."
    aside={<details className="legend-definition" style={{ marginTop: 8 }}>
      <summary>Input provenance and remaining method details</summary>
      <p>Input: <code>{data.source.input_file}</code>. Upstream record: {typeof data.source.upstream_record === 'string' ? data.source.upstream_record : 'identified in the export'}.</p>
      <p>{data.source.timestamp_basis}. {data.source.finite_handling}</p>
      <p>Input SHA-256: <code style={{ overflowWrap: 'anywhere' }}>{data.source.input_sha256}</code></p>
      <ul>{data.paper.unresolved_for_exact_reproduction.map((reason) => <li key={reason}>{reason}</li>)}</ul>
    </details>} />
}
