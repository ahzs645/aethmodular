import { useMemo } from 'react'
import * as d3 from 'd3'
import { ChartFrame, Empty, Note, Segmented } from '@/components/ChartFrame'
import { HeatMatrix } from '@/components/HeatMatrix'
import { useCorrelationColours } from '@/lib/colourSchemes'
import { chemText, fmt } from '@/lib/format'
import { ExcludedNote, useCountedFilter, useExclusionSplit } from '@/lib/markedRows'
import { PAPER_ORDER } from '@/lib/pmfPaper'
import { spearman } from '@/lib/stats'
import type { FilterRow, PmfFile, PmfRow } from '@/lib/types'
import { useSearchParam } from '@/lib/url'

/** measured species in reading order: carbon and smoke, secondary ions, crustal elements, sodium, metals */
const SPECIES = ['EC (FTIR)', 'HIPS Fabs', 'Potassium', 'Sulfate', 'Ammonium', 'Nitrate', 'Silicon', 'Aluminum', 'Iron', 'Titanium', 'Calcium', 'Magnesium', 'Sodium', 'Zinc', 'Lead']
const MASS = 'PM2.5 mass'
/** fewer pairs than this leave a cell empty */
const MIN_PAIRS = 10
const BASES = { amount: 'Amounts', share: 'Shares' } as const
type Basis = keyof typeof BASES

/**
 * What each PMF factor moves with among the species measured on the same filters: the check of a factor's name that
 * the model itself does not make (docs/pmf-study-2026-12-24.md: "Sea Salt Mixed" follows silicon, not sodium). Live
 * Spearman correlations on the PMF days in view. Amounts set the factor's K_F contribution against the species, both
 * per m³; Shares divide them by the day's apportioned organic matter and by PM2.5 mass, so a heavy day alone does not
 * make everything correlate. `fieldRows` are the site's filter rows, joined on filter id as the source stack does.
 */
export function SourceTracers({ pmf, rows: inView, fieldRows }: { pmf: PmfFile; rows: PmfRow[]; fieldRows: FilterRow[] }) {
  const isCounted = useCountedFilter()
  const rows = useMemo(() => inView.filter((r) => isCounted(r.id)), [inView, isCounted])
  const nMarked = useExclusionSplit(inView, (r) => r.id).marked.length
  const [basis, setBasis] = useSearchParam<Basis>('pmftr.basis', 'amount', Object.keys(BASES) as Basis[])
  const colours = useCorrelationColours('pmf-tracers')
  const sources = useMemo(() => [...pmf.sources].sort((a, b) => PAPER_ORDER.indexOf(a.label) - PAPER_ORDER.indexOf(b.label)).map((s) => s.label), [pmf.sources])
  const { species, cells, days } = useMemo(() => {
    const byId = new Map(fieldRows.map((r) => [r.id, r]))
    const joined = rows.flatMap((p) => { const r = byId.get(p.id); return r ? [{ p, r }] : [] })
    const measured = (r: FilterRow, f: string) => {
      const v = r[f], m = r[MASS]
      if (typeof v !== 'number' || !Number.isFinite(v)) return null
      return basis === 'amount' ? v : typeof m === 'number' && m > 0 ? v / m : null
    }
    const factor = (p: PmfRow, s: string) => (basis === 'amount' ? p.ugm3 : p.fraction)[s] ?? null
    const cell = (s: string, f: string) => {
      const pairs = joined.flatMap(({ p, r }) => { const a = factor(p, s), b = measured(r, f); return a === null || b === null ? [] : [[a, b] as const] })
      return { n: pairs.length, rho: spearman(pairs.map((x) => x[0]), pairs.map((x) => x[1]), { minN: MIN_PAIRS }) }
    }
    const kept = SPECIES.filter((f) => joined.filter(({ r }) => measured(r, f) !== null).length >= MIN_PAIRS)
    return { species: kept, cells: sources.map((s) => kept.map((f) => cell(s, f))), days: joined.length }
  }, [rows, fieldRows, sources, basis])
  const color = d3.scaleQuantize<string>().domain([-1, 1]).range(colours.stops)
  const at = (s: string, f: string) => cells[sources.indexOf(s)]?.[species.indexOf(f)]?.rho ?? null
  const si = at('Sea Salt Mixed', 'Silicon'), na = at('Sea Salt Mixed', 'Sodium')
  const units = basis === 'amount' ? 'each factor\'s contribution (K_F) against the species, both per m³ of air' : 'each factor\'s share of the day\'s organic matter against the species\' share of PM₂.₅ mass'
  return (
    <ChartFrame id="pmf-tracers" title="What each PMF source moves with — the factors against the species measured on the same filters"
      subtitle={`Spearman ρ over ${days} ${pmf.site_name} PMF days in view: ${units}.${si !== null && na !== null ? ` “Sea Salt Mixed” follows silicon (${fmt(si, 2)}) ${na < si ? 'more than' : 'no more than'} sodium (${fmt(na, 2)}).` : ''} Its spectrum also has clay bands, so read that factor as mineral dust; the published names are kept. Ions and elements are measured separately from the FTIR spectra the PMF was fitted to; EC (FTIR) is not, so its column is a consistency check only.`}
      provenance="pmf.json and the site's filter record, joined on filter ID · names: docs/pmf-study-2026-12-24.md"
      controls={<Segmented label="Compare" value={basis} options={Object.keys(BASES) as Basis[]} onChange={setBasis} optionLabel={(b) => BASES[b]}
        title="Amounts per m³ of air, or shares (of organic matter and of PM2.5 mass), which take out days that are heavy in everything" />}>
      {days < MIN_PAIRS || !species.length ? <Empty>Too few PMF days in view with measured species ({days}).</Empty>
        : <HeatMatrix rows={sources} columns={species} color={color} cellWidth={[34, 66]} gap={2} colLabels="rotate" colLabelAngle={-50} rowLabelSize={11.5} cellLabels="always"
          cell={(i, j) => { const { rho, n } = cells[i][j]
            return { value: rho, label: rho === null ? null : fmt(rho, 2), tip: [`${sources[i]} × ${chemText(species[j])}`, `Spearman ρ ${rho === null ? `not shown under ${MIN_PAIRS} filters` : fmt(rho, 3)}`, `n = ${n} filters`] } }}
          legend={{ scheme: colours.scheme, label: 'Spearman ρ', format: (v) => fmt(v, 1) }} />}
      {si !== null && na !== null && si > na && <Note>“Sea Salt Mixed” follows silicon ({fmt(si, 2)}), not sodium ({fmt(na, 2)}): read it as mineral dust. The published name is kept.</Note>}
      <ExcludedNote count={nMarked} />
    </ChartFrame>
  )
}
