import { useMemo } from 'react'
import { BarRows } from '@/components/BarRows'
import { ChartGuide } from '@/components/ChartGuide'
import { Segmented } from '@/components/ChartFrame'
import { DataTable } from '@/components/DataTable'
import { IntervalStrip } from '@/components/IntervalStrip'
import { Key } from '@/components/Key'
import { fmt } from '@/lib/format'
import { baselineTests, errorModels, factorRows, repeats, verdict, type CountRow } from '@/lib/pmfCount'
import { pmfColor } from '@/lib/pmfPaper'
import { baselineColor, INK } from '@/lib/theme'
import { useSearchParam } from '@/lib/url'
import { SiteFactorCount } from './SiteFactorCount'

const parts = ['Addis', 'All sites', 'Baselines'] as const
const nameOf = (r: CountRow, k: string) => r.factor !== 'sum' ? r.factor : k === '4' ? 'Wood + charcoal' : 'Wood + charcoal, added'
const colorOf = (r: CountRow) => r.factor === 'sum' ? INK.fit : pmfColor(r.factor)
const signed = (v: number) => (v > 0 ? '+' : v < 0 ? '−' : '') + fmt(Math.abs(v), 2)

/** How many factors hold: at Addis factor by factor, at every site, and what the baseline changes. */
export function FactorCount() {
  const [part, setPart] = useSearchParam<typeof parts[number]>('replay.count', parts[0], parts)
  return <>
    <div className="frame-controls"><Segmented label="Show" options={parts} value={part} onChange={setPart} /></div>
    {part === 'Addis' ? <AddisCount /> : part === 'All sites' ? <SiteFactorCount /> : <Baselines />}
  </>
}

function AddisCount() {
  const [errors, setErrors] = useSearchParam<typeof errorModels[number]>('replay.errors', errorModels[0], errorModels)
  const counts = repeats[errors], tables = factorRows[errors]
  const air = baselineColor('AIRSpec'), vib = baselineColor('VIBES', 70)
  const listed = useMemo(() => (['4', '5'] as const).flatMap(k => tables[k].map(r => ({ ...r, k, key: k + r.factor }))), [tables])
  return <>
    <div className="frame-controls">
      <strong>At Addis, four factors come back from half the data. Five do not, mainly because the split between wood and charcoal changes.</strong>
      <Segmented label="Measurement error" options={errorModels} value={errors} onChange={setErrors}
        optionLabel={v => v === errorModels[0] ? 'Field blanks' : 'Blanks + 10 % of signal'} />
      <ChartGuide trigger="How this was tested" heading="Counting the factors">
        <p>We divided the months of the 245 Addis filters at random into two halves and fitted each half alone, 100 times. A factor comes back when its two shapes agree at a cosine above 0.9.</p>
        <p>The shares come from a second test: whole months drawn with replacement, 100 times, each refitted. They are shares of the fitted signal, not of organic matter, so they cannot be compared with the published shares.</p>
        <p>The four-factor fit has one factor where the paper has wood and charcoal. Its shape resembles both.</p>
        <p>Error is the spread of 19 field blanks at each wavenumber. The second option adds 10 % of the signal, similar to the extra error many IMPROVE studies use.</p>
        <p>Failing this test does not disprove five sources. In simulated data built from exactly five factors, all five came back in 62 % of splits. No factor here was checked against a direct marker of wood or charcoal.</p>
      </ChartGuide>
    </div>
    <h3>Does every factor come back at Addis?</h3>
    <BarRows rowHeight={34} barHeight={24} domain={[0, 100]} format={v => fmt(v, 0)} axis={{ ticks: 5, label: 'Random splits in which every factor comes back (%)' }}
      rows={Object.keys(counts.AIRSpec).map(k => ({ key: k, label: k + ' factors', valueLabel: counts.AIRSpec[k] + ' / ' + counts.VIBES[k],
        bars: [{ key: 'AIRSpec', value: counts.AIRSpec[k], color: air }, { key: 'VIBES', value: counts.VIBES[k], color: vib }],
        tip: [k + ' factors', 'AIRSpec · ' + counts.AIRSpec[k] + ' of 100 splits', 'VIBES · ' + counts.VIBES[k] + ' of 100 splits'] }))} />
    <Key items={[{ label: 'AIRSpec baseline', color: air, kind: 'bar' }, { label: 'VIBES baseline', color: vib, kind: 'bar' }]} />
    <h3>Which factors come back, and how far do their shares move?</h3>
    <IntervalStrip labelWidth={190} rowHeight={26} minPanelWidth={240}
      panels={[{ heading: 'Comes back', label: 'Splits (%)', domain: [0, 100], stems: true, format: v => fmt(v, 0) },
        { heading: 'Share', label: 'Fitted signal (%)', domain: [0, 50], format: v => fmt(v, 0) }]}
      blocks={(['4', '5'] as const).map(k => ({ key: k, title: k + ' factors', rows: tables[k].map(r => ({ key: r.factor, label: nameOf(r, k),
        marks: [r.repeat === null ? [] : [{ mid: r.repeat, color: colorOf(r) }], [{ ...r.share, color: colorOf(r) }]],
        tip: [nameOf(r, k) + ' · ' + k + ' factors', ...(r.repeat === null ? ['Two factors of the fit, added'] : ['Comes back in ' + r.repeat + ' of 100 splits']),
          'Share · ' + fmt(r.share.mid!, 1) + ' %, from ' + fmt(r.share.lo, 1) + ' to ' + fmt(r.share.hi, 1) + ' %'] })) }))} />
    <DataTable rows={listed} rowKey={r => r.key} columns={[
      { key: 'k', label: 'Fit', value: r => r.k + ' factors' },
      { key: 'factor', label: 'Factor', value: r => nameOf(r, r.k) },
      { key: 'repeat', label: 'Comes back, %', num: true, value: r => r.repeat === null ? '—' : String(r.repeat) },
      { key: 'share', label: 'Share, %', num: true, value: r => fmt(r.share.mid!, 1) },
      { key: 'range', label: '5th to 95th percentile', num: true, value: r => fmt(r.share.lo, 1) + ' to ' + fmt(r.share.hi, 1) },
    ]} />
    <p className="chart-note">AIRSpec 6/4 baseline. “Sea Salt Mixed” behaves like mineral dust.</p>
  </>
}

function Baselines() {
  const air = baselineColor('AIRSpec'), vib = baselineColor('VIBES', 70)
  return <>
    <div className="frame-controls">
      <strong>At Addis, VIBES factors follow PM2.5, ammonium, HIPS and sulfate more closely. AIRSpec factors follow silicon.</strong>
      <ChartGuide trigger="How to read this" heading="Two baselines, four factors each">
        <p>We fitted four factors to the 245 Addis filters on each baseline. The four amounts predict the ranks of each measurement, with whole months left out in turn. A higher R² means the factors follow that measurement more closely. It does not name a source.</p>
        <p>The difference counts as clear when the 95 % interval of VIBES minus AIRSpec, over resampled months, excludes zero.</p>
        <p>VIBES gives different factors, not cleaner copies of the same ones, so the published names do not carry over. We keep AIRSpec 6/4 as the main baseline and VIBES as a second check. This comparison always uses field blank errors.</p>
      </ChartGuide>
    </div>
    <IntervalStrip labelWidth={150} rowHeight={26} minPanelWidth={260} noteWidth={140}
      panels={[{ label: 'R² on ranks, months left out', domain: [0, 1], format: v => fmt(v, 1) }]}
      blocks={[{ key: 'tests', rows: baselineTests.map(t => ({ key: t.name, label: t.name, note: verdict(t.diff),
        marks: [[{ mid: null, lo: Math.min(t.airspec, t.vibes), hi: Math.max(t.airspec, t.vibes), color: INK.muted, faint: true },
          { mid: t.airspec, color: air }, { mid: t.vibes, color: vib }]],
        tip: [t.name + ' · ' + t.n + ' filters', 'AIRSpec · ' + fmt(t.airspec, 2), 'VIBES · ' + fmt(t.vibes, 2),
          'VIBES minus AIRSpec · 95 % interval ' + signed(t.diff[0]) + ' to ' + signed(t.diff[1]), verdict(t.diff)] })) }]} />
    <Key items={[{ label: 'AIRSpec baseline', color: air }, { label: 'VIBES baseline', color: vib }]} />
    <DataTable rows={baselineTests} rowKey={t => t.name} columns={[
      { key: 'name', label: 'Measurement', value: t => t.name }, { key: 'n', label: 'Filters', num: true, value: t => String(t.n) },
      { key: 'a', label: 'AIRSpec R²', num: true, value: t => fmt(t.airspec, 2) }, { key: 'v', label: 'VIBES R²', num: true, value: t => fmt(t.vibes, 2) },
      { key: 'd', label: 'Difference, 95 % interval', num: true, value: t => signed(t.diff[0]) + ' to ' + signed(t.diff[1]) },
      { key: 'w', label: 'Reading', value: t => verdict(t.diff) },
    ]} />
  </>
}
