import type { FilterRow, MetaFile, PmfFile, PmfRow } from '@/lib/types'
import { DominanceHistogram } from './DominanceHistogram'
import { PmfCoverage } from './PmfCoverage'
import { ResidualVsBiomass } from './ResidualVsBiomass'
import { SourceTracers } from './SourceTracers'

/**
 * The PMF sources tab's charts after the source stack: which measured species each factor follows, what the PMF solution covers (ETAD_Factor_Analysis c11–13),
 * how dominant its dominant factor is (dominant_source_threshold_analysis c12), and the method difference against the
 * biomass share by season (ETAD_Factor_Analysis c37–38). One component, so the tab mounts them with one line.
 */
export function PmfDiagnostics({ pmf, rows, fieldRows, meta }: { pmf: PmfFile; rows: PmfRow[]; fieldRows: FilterRow[]; meta: MetaFile }) {
  return <>
    <SourceTracers pmf={pmf} rows={rows} fieldRows={fieldRows} />
    <PmfCoverage pmf={pmf} rows={rows} meta={meta} />
    <DominanceHistogram pmf={pmf} rows={rows} />
    <ResidualVsBiomass pmf={pmf} rows={rows} meta={meta} />
  </>
}
