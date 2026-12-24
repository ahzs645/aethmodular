import { ChartGuide } from '@/components/ChartGuide'
import { DataTable } from '@/components/DataTable'
import { IntervalStrip } from '@/components/IntervalStrip'
import { fmt } from '@/lib/format'
import { pmfColor } from '@/lib/pmfPaper'
import { published, splitParts, splitRows, type Span } from '@/lib/pmfSplit'
import { INK } from '@/lib/theme'

const text = (s: Span) => fmt(s.lo, 1) + (s.mid === null ? ' to ' : ' / ' + fmt(s.mid, 1) + ' / ') + fmt(s.hi, 1) + ' %'
const domain: Record<string, [number, number]> = { wood: [0, 55], charcoal: [15, 70], sum: [35, 90] }

/** Wood, charcoal and their sum over the choice of blanks. The three panels span 55 points each, so widths compare. */
export function BlankSplit() {
  return <>
    <div className="frame-controls">
      <strong>The split between wood and charcoal depends on the blanks and the baseline. The sum moves less.</strong>
      <ChartGuide trigger="How this was computed" heading="Split over blank sets">
        <p>The 2023 solution needs 12 field blanks and the list used is unknown. We refitted the same filters with every choice of 12 of the 19 blanks and read off each fit’s share of organic matter.</p>
        <p>A bar runs from the 5th to the 95th percentile and the dot is the median. The first row is the range reported for the fits kept because they match the paper, with no median recorded. The dashed line is the published share. All three panels span 50 percentage points, so bar widths can be compared.</p>
        <p>Wide Huber loss, the best unrotated fit of each blank set, 398 channels. The first row covers all three losses. The last two rows repeat every blank set on AIRSpec baselines with fewer (4/3) and more (8/5) degrees of freedom than the study’s 6/4. On VIBES baselines the five factors no longer match the published ones, so those fits are not drawn. The published amounts helped choose its fits, so its agreement with the paper is not independent.</p>
      </ChartGuide>
    </div>
    <IntervalStrip labelWidth={190} rowHeight={30} minPanelWidth={200}
      panels={splitParts.map(p => ({ label: p.label + ' (% of OM)', domain: domain[p.key],
        marker: { value: published[p.key], label: 'Published ' + fmt(published[p.key], 1) }, format: v => fmt(v, 0) }))}
      blocks={[{ key: 'blanks', rows: splitRows.map(r => ({ key: r.key, label: r.label,
        tip: [r.label + ' · ' + r.fits.toLocaleString('en-US') + ' fits', ...splitParts.map(p => p.label + ' · ' + text(r[p.key])),
          r.range ?? '5th percentile / median / 95th percentile', r.note],
        marks: splitParts.map(p => [{ ...r[p.key], color: p.factor ? pmfColor(p.factor) : INK.fit }]) })) }]} />
    <DataTable rows={splitRows} rowKey={r => r.key} columns={[
      { key: 'label', label: 'Fits', value: r => r.label },
      { key: 'n', label: 'Number', num: true, value: r => r.fits.toLocaleString('en-US') },
      ...splitParts.map(p => ({ key: p.key, label: p.label + ' · published ' + fmt(published[p.key], 1) + ' %', num: true, value: (r: typeof splitRows[number]) => text(r[p.key]) })),
    ]} />
    <p className="chart-note">5th percentile / median / 95th percentile. The first row is a reported range. OM is organic matter.</p>
  </>
}
