import { useMemo } from 'react'
import * as d3 from 'd3'
import { ChartGuide } from '@/components/ChartGuide'
import { Segmented } from '@/components/ChartFrame'
import { DataTable } from '@/components/DataTable'
import { HeatMatrix } from '@/components/HeatMatrix'
import { holds, mostFactors, siteCounts, siteErrors, siteRanks, siteRow, sitesHolding, smallerAddis } from '@/lib/pmfCount'
import { usePmfSites } from '@/lib/pmfSites'
import { INK } from '@/lib/theme'
import { useSearchParam } from '@/lib/url'

const color = d3.scaleSequential(d3.interpolateBlues).domain([0, 100])
const columns = siteRanks.map(k => ({ key: String(k), label: k + ' factors', short: String(k) }))

/** The half-split test at every site with enough filters, and at Addis cut down to their size. */
export function SiteFactorCount() {
  const { name } = usePmfSites()
  const [errors, setErrors] = useSearchParam<typeof siteErrors[number]>('replay.blanks', siteErrors[0], siteErrors)
  const four = sitesHolding(4, errors), five = sitesHolding(5, errors)
  const rows = useMemo(() => siteCounts.map(s => ({ key: s.site, label: name(s.site), suffix: 'n=' + s.n })), [name])
  return <>
    <div className="frame-controls">
      <strong>Four factors hold at {four} of {siteCounts.length} sites, and five at {five || 'none'}.</strong>
      <Segmented label="Measurement error from" options={siteErrors} value={errors} onChange={setErrors}
        optionLabel={v => v === 'Both' ? 'Lower of the two' : v === 'Own blanks' ? 'Each site’s blanks' : 'Addis blanks'} />
      <ChartGuide trigger="How the sites were tested" heading="The same test at every site">
        <p>Every site with at least 60 filters over 8 months, 50 random splits by whole months, AIRSpec 6/4. A number of factors holds when every factor comes back in at least {holds} % of the splits. Outlined cells hold.</p>
        <p>With 50 splits a value near {holds} % can fall on either side by chance, and Addis differs a little from the 100 splits in the first part.</p>
        <p>The error at each wavenumber comes from field blanks. The refits on this page use the Addis blanks by default. We repeated the test with each site’s own blanks, and the result changed at several sites, Santiago and Pretoria among them. The first view takes the lower of the two values.</p>
        <p>A number that fails may only need more filters. Addis cut down to fewer random filters, in the table below, shows how much sample size alone costs.</p>
        <p>This is about reading factors as sources. A library with more factors can still reconstruct new spectra well.</p>
      </ChartGuide>
    </div>
    <HeatMatrix ariaLabel="Splits in which every factor comes back, by site and number of factors" rows={rows} columns={columns} keyboard center color={color}
      maxLabelWidth={185} cellWidth={[42, 120]} cellHeight={24} gap={2} radius={2} rowLabelAlign="start" pinRowLabels format={v => String(v)}
      cell={(i, j) => { const s = siteCounts[i], v = siteRow(s, errors)[j], ok = v >= holds
        return { value: v, stroke: ok ? INK.text : undefined, strokeWidth: ok ? 1.5 : undefined,
          tip: [name(s.site) + ' · ' + siteRanks[j] + ' factors', 'Addis blanks · ' + s.addis[j] + ' % of 50 splits', 'Own blanks · ' + s.own[j] + ' % of 50 splits', s.n + ' filters over ' + s.months + ' months'] } }}
      legend={{ label: 'Splits in which every factor comes back (%)', width: 190, ticks: 5, format: v => String(v) }} />
    <p className="chart-note">Outlined cells hold: every factor comes back in at least {holds} % of the splits.</p>
    <DataTable rows={siteCounts} rowKey={s => s.site} columns={[
      { key: 'site', label: 'Site', value: s => name(s.site) }, { key: 'n', label: 'Filters', num: true, value: s => String(s.n) },
      { key: 'm', label: 'Months', num: true, value: s => String(s.months) },
      ...(['Addis blanks', 'Own blanks', 'Both'] as const).map(e => ({ key: e, label: e === 'Both' ? 'Hold with both' : 'Most that hold, ' + (e === 'Own blanks' ? 'own blanks' : e), num: true,
        value: (s: typeof siteCounts[number]) => String(mostFactors(siteRow(s, e)) ?? '—') })),
    ]} />
    <h3>What do fewer filters do?</h3>
    <DataTable rows={smallerAddis} rowKey={s => String(s.n)} columns={[
      { key: 'n', label: 'Addis filters used', value: s => s.n === smallerAddis[0].n ? 'All ' + s.n : s.n + ' at random' },
      ...siteRanks.map((k, j) => ({ key: String(k), label: k + ' factors, %', num: true, value: (s: typeof smallerAddis[number]) => String(s.counts[j]) })),
    ]} />
  </>
}
