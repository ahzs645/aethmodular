import { useMemo } from 'react'
import { scaleQuantize } from 'd3'
import { ChartFrame, Empty } from '@/components/ChartFrame'
import { ChartGuide } from '@/components/ChartGuide'
import { DataTable } from '@/components/DataTable'
import { HeatMatrix } from '@/components/HeatMatrix'
import { Key } from '@/components/Key'
import { SpectrumPlot } from '@/components/SpectrumPlot'
import { useColourScheme } from '@/lib/colourSchemes'
import { useLoaded } from '@/lib/data'
import { usePmfSites } from '@/lib/pmfSites'
import { INK } from '@/lib/theme'
import { useSearchParam } from '@/lib/url'
import { loadWoodSmoke, scaled, showsWood, smokeMonths, type SmokeGroup, type WoodSmoke as Data } from '@/lib/woodSmoke'

const columns = ['All year', ...smokeMonths].map(m => ({ key: m, label: m, short: m === 'All year' ? 'All' : m[0] }))
const range = (g: SmokeGroup) => g.share === null ? 'No clear bump' : g.share + ' %, from ' + g.lo + ' to ' + g.hi + ' %'

/** Which sites and months carry the lignin peak that wood smoke has and coal smoke does not. */
export function WoodSmoke() {
  const { data, error } = useLoaded('woodsmoke', loadWoodSmoke)
  return <ChartFrame id="woodsmoke" title="Where does wood smoke show?" source="gallery/app/src/charts/pmf/WoodSmoke.tsx"
    subtitle="The narrow lignin peak near 1515 cm⁻¹ in the raw FTIR scans, by site and calendar month"
    provenance="gallery/data/export_wood_smoke.py, from the public raw scans. Laboratory spectra: Yazdani et al. (2021), doi.org/10.5281/zenodo.4882967, CC BY 4.0.">
    {data ? <Marker data={data} /> : <Empty>{error || 'Loading…'}</Empty>}
  </ChartFrame>
}

function Marker({ data }: { data: Data }) {
  const { name } = usePmfSites()
  const codes = useMemo(() => data.sites.map(s => s.site), [data])
  const [site, setSite] = useSearchParam<string>('smoke.site', 'ETAD', codes)
  const [month, setMonth] = useSearchParam<string>('smoke.month', 'All year', columns.map(c => c.key))
  const palette = useColourScheme('woodsmoke', 'sequential', 'Oranges')
  const color = useMemo(() => scaleQuantize<string>().domain([0, 100]).range(palette.stops), [palette.stops.join()])
  const row = codes.indexOf(site), col = columns.findIndex(c => c.key === month)
  const at = (i: number, j: number) => j ? data.sites[i].months[j - 1] : data.sites[i].year
  const picked = at(row, col), chosen = name(site) + (col ? ' · ' + month : ' · all year')
  const strong = data.sites.filter(s => showsWood(s.year, data.limit)).map(s => name(s.site))
  const partial = data.sites.filter(s => !showsWood(s.year, data.limit) && (s.year.share ?? 0) > data.limit).map(s => name(s.site))
  const wood = data.lab.find(l => l.label === 'Fresh wood smoke')!
  const without = useMemo(() => {
    const rows = data.sites.filter(s => (s.year.share ?? 100) < 10).map(s => scaled(s.year.shape, data.grid))
    return { n: rows.length, y: data.grid.map((_, i) => rows.reduce((a, r) => a + r[i], 0) / rows.length) }
  }, [data])
  const lines = [
    { id: 'wood', label: wood.label + ', laboratory', y: wood.shape, color: INK.warn, dash: '6 3' },
    { id: 'without', label: 'Sites without the peak, mean of ' + without.n, y: without.y, color: INK.muted, dash: '2 3' },
    ...(picked ? [{ id: 'site', label: chosen, y: picked.shape, color: INK.accent, dash: undefined }] : []),
  ].map(l => ({ ...l, wn: data.grid, y: scaled(l.y, data.grid), role: 'line' as const, width: l.id === 'site' ? 2.5 : 1.8 }))
  return <>
    <div className="frame-controls">
      <strong>Wood smoke shows clearly in {strong.join(', ').replace(/, ([^,]*)$/, ' and $1')}{partial.length ? ', and probably in ' + partial.join(' and ') : ''}.</strong>
      <ChartGuide trigger="How this is measured" heading="Reading the lignin peak">
        <p>Wood contains lignin, and its smoke leaves a narrow infrared peak at 1515 cm⁻¹. Most sites have only a broad hump nearby, centred around 1526 cm⁻¹.</p>
        <p>For each site and month we average the raw scans, subtract the site’s mean field blank, and fit both shapes on a curved background. The number is the narrow peak’s part of the whole bump. It says how much the bump looks like wood smoke, not how much smoke there is.</p>
        <p>In the laboratory, fresh wood smoke gives {wood.lo} to {wood.hi} % and coal smoke at most {data.limit} %. Outlined cells have their whole 5 to 95 % range above {data.limit} %.</p>
        <p>A low number does not rule out wood smoke. Ageing in the air removes lignin: aged wood smoke gives {data.lab.find(l => l.label === 'Aged wood smoke')!.lo} to 100 %.</p>
        <p>Leaves, crop waste and dung contain lignin too, so read the peak as burning of wood or other plant fuel.</p>
        <p>Charcoal and kerosene smoke are not tested here. The only public spectra of them have water vapour lines across this band.</p>
        <p>A dash means the two shapes do not describe the bump. An empty cell has fewer than four filters. Ilorin has only 12 filters and 2 blanks. The Samples settings do not change this view.</p>
      </ChartGuide>
    </div>
    <HeatMatrix ariaLabel="Narrow lignin peak as a percent of the bump, by site and month" columns={columns} color={color} keyboard center
      rows={data.sites.map(s => ({ key: s.site, label: name(s.site), suffix: 'n=' + s.year.n }))} focusCell={[row, col]}
      maxLabelWidth={185} cellWidth={[24, 62]} cellHeight={21} gap={2} radius={2} rowLabelAlign="start" pinRowLabels colLabels="fit" format={v => String(v)}
      onCell={(i, j) => { if (at(i, j)) { setSite(codes[i]); setMonth(columns[j].key) } }} onRow={i => { setSite(codes[i]); setMonth('All year') }} selectedRow={row}
      cell={(i, j) => {
        const g = at(i, j), here = i === row && j === col, on = showsWood(g, data.limit)
        return { value: g?.share, label: !g ? null : g.share === null ? '–' : String(g.share),
          stroke: here ? INK.accent : on ? INK.text : undefined, strokeWidth: here ? 2.5 : on ? 1.5 : undefined,
          tip: [name(codes[i]) + ' · ' + columns[j].label, ...(g ? [range(g), g.n + ' filters', 'Peak height ' + g.height.toFixed(2) + ' thousandths of absorbance'] : ['Fewer than four filters'])] }
      }}
      legend={{ scheme: palette.scheme, label: 'Narrow lignin peak, part of the bump (%)', width: 190, ticks: 5, format: v => String(v) }} />
    <p className="chart-note">Outlined cells are above every coal smoke in the laboratory ({data.limit} %). Click a cell to see its band below.</p>
    <h3>{chosen}</h3>
    <SpectrumPlot series={lines} window={[1552, 1476]} height={250} yClip={[-1.5, 2]} yLabel="Band height, top set to 1" yFormat={v => v.toFixed(1)}
      hover="readout" zeroLine markers={[{ at: 1515, label: 'Lignin 1515' }]} />
    <Key items={lines.map(l => ({ label: l.label, color: l.color, kind: l.dash ? 'dash' as const : 'line' as const }))} />
    {picked && <p className="chart-note">{range(picked)} · {picked.n} filters. Curved background removed from every line.</p>}
    <DataTable rows={data.sites} rowKey={s => s.site} highlight={s => s.site === site} columns={[
      { key: 'site', label: 'Site', value: s => name(s.site) }, { key: 'n', label: 'Filters', num: true, value: s => String(s.year.n) },
      { key: 'b', label: 'Blanks', num: true, value: s => String(s.blanks) },
      { key: 's', label: 'Lignin part, %', num: true, value: s => s.year.share === null ? '–' : String(s.year.share) },
      { key: 'r', label: '5th to 95th percentile', num: true, value: s => s.year.share === null ? '–' : s.year.lo + ' to ' + s.year.hi },
      { key: 'm', label: 'Months above coal smoke', value: s => smokeMonths.filter((_, j) => showsWood(s.months[j], data.limit)).join(', ') || '–' },
    ]} />
  </>
}
