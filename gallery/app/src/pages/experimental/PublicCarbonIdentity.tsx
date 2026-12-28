import { useMemo } from 'react'
import { ChartFrame, Empty } from '@/components/ChartFrame'
import { DataTable } from '@/components/DataTable'
import { useGalleryData } from '@/hooks/useGalleryData'
import { useExport } from '@/lib/data'
import { ExcludedNote, useCountedFilter } from '@/lib/markedRows'
import { quantile, regression } from '@/lib/stats'
import { fmt } from '@/lib/format'
import type { FilterRow } from '@/lib/types'
import { sourceOf } from './shared'

const source = sourceOf('PublicCarbonIdentity')
const EC = 'EC (ChemSpec FTIR)', BC = 'BC (public HIPS)'
type PublicRow = { id: string } & Record<string, unknown>
const COMPARISONS = [
  { pub: EC, name: 'EC (ChemSpec_EC_PM2.5)', own: 'EC (FTIR)', ownName: 'our FTIR EC', reads: 'The same measurement' },
  { pub: BC, name: 'BC (public PM2.5 file)', own: 'HIPS Fabs', ownName: 'our HIPS Fabs', reads: 'The same measurement: Fabs ÷ 10' },
  { pub: EC, name: 'EC (ChemSpec_EC_PM2.5)', own: 'HIPS Fabs', ownName: 'our HIPS Fabs', reads: 'Two methods: FTIR against HIPS' },
] as const

/**
 * What counts as an independent reference (ftir_27_chemspec_circularity): SPARTAN's public carbon columns set against
 * the project's own FTIR EC and HIPS Fabs on the same filters. R² of 1 with one fixed ratio means the public number is
 * our own under another name, so it cannot settle a disagreement between them. Live, on the filters that carry both.
 */
export function PublicCarbonIdentity() {
  const { data } = useGalleryData()
  const pub = useExport<{ rows: PublicRow[] }>('spartan_reference.json')
  const isCounted = useCountedFilter()
  const { rows, nOut } = useMemo(() => {
    const own = new Map<string, FilterRow>((data?.filters.rows ?? []).map((r) => [r.id, r]))
    const shared = (pub.data?.rows ?? []).flatMap((p) => { const r = own.get(p.id); return r ? [{ p, r }] : [] })
    const counted = shared.filter(({ p }) => isCounted(p.id))
    return { nOut: shared.length - counted.length, rows: COMPARISONS.flatMap((c) => {
      const xy = counted.flatMap(({ p, r }) => { const y = p[c.pub], x = r[c.own]
        return typeof x === 'number' && typeof y === 'number' && x > 0 && y > 0 ? [{ x, y }] : [] })
      if (xy.length < 3) return []
      const ratios = xy.map((d) => d.y / d.x)
      return [{ ...c, n: xy.length, r2: regression(xy.map((d) => d.x), xy.map((d) => d.y))?.r2 ?? null,
        ratio: quantile(ratios, 0.5), lo: quantile(ratios, 0.05), hi: quantile(ratios, 0.95) }]
    }) }
  }, [data, pub.data, isCounted])
  return (
    <ChartFrame id="xd-public-carbon" source={source('PublicCarbonIdentity')}
      title="What is not an independent reference" finding="SPARTAN’s public EC and BC are the FTIR and HIPS values again"
      subtitle="The public SPARTAN carbon columns against the project’s own values on the same filters, at the sites where we hold both. An R² of 1 with one fixed ratio means the same measurement under another name, so neither column can say whether FTIR or HIPS is right. Only thermal-optical carbon on a paired quartz filter can, which is what the Adama pairs are for."
      provenance="spartan_reference.json and filters.json, joined on filter ID · research/ftir_ec_phase3/ftir_27_chemspec_circularity.ipynb">
      {pub.error ? <Empty>Could not load the public SPARTAN table ({pub.error}).</Empty>
        : !rows.length ? <Empty>{pub.data && data ? 'No filter carries both the public and our own values.' : 'Loading the public SPARTAN table…'}</Empty>
          : <DataTable rows={rows} rowKey={(r) => r.pub + r.own} columns={[
            { key: 'pub', label: 'Public column', value: (r) => r.name },
            { key: 'own', label: 'Compared with', value: (r) => r.ownName },
            { key: 'n', label: 'Filters', num: true, value: (r) => r.n.toLocaleString() },
            { key: 'r2', label: 'R²', num: true, value: (r) => fmt(r.r2, 4) },
            { key: 'ratio', label: 'Public ÷ ours, median', num: true, value: (r) => fmt(r.ratio, 3) },
            { key: 'range', label: '5th to 95th percentile', num: true, value: (r) => `${fmt(r.lo, 3)} to ${fmt(r.hi, 3)}` },
            { key: 'reads', label: 'What it is', value: (r) => r.reads },
          ]} />}
      <ExcludedNote count={nOut} />
    </ChartFrame>
  )
}
