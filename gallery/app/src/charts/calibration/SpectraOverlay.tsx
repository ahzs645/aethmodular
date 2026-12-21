import { ChartFrame, Empty } from '@/components/ChartFrame'
import { useChartOptions } from '@/lib/chartOptions'
import { useFitHeight } from '@/lib/chartFit'
import { SpectrumComparison, useSpectrumDisplay } from '@/components/SpectrumDisplay'
import { Marker } from '@/components/RefLines'
import { fitsWidth } from '@/lib/fitLabel'
import { FONT, INK } from '@/lib/theme'
import { PREPROCESSING, label } from '@/lib/labels'
import { FixedSetNote } from '@/lib/markedRows'

const MARKS = [{ wn: 1600, label: '~1600 aromatic / carboxylate' }, { wn: 2920, label: 'C–H stretch' }, { wn: 1720, label: 'C=O' }]

export interface SpectrumSeries {
  label: string
  color: string
  wn: number[]
  median: number[]
  q25: number[]
  q75: number[]
  dash?: string
}

/**
 * Median spectrum with an interquartile band, one per series, wavenumber
 * decreasing to the right as FTIR convention has it. Used twice on the
 * Calibration tab: the three selection cohorts against the Addis median
 * (Ann's multi-cohort ask), and every SPARTAN evaluation site against each
 * other. The spectra space (raw or AIRSpec-baselined) is a control because
 * the two disagree about what the ~1600 cm⁻¹ Addis band even looks like.
 */
export function SpectraOverlay({
  id, title, subtitle, provenance, bySpace, defaultSpace = 'raw', fixedSet,
}: {
  id: string
  title: string
  subtitle: string
  provenance: string
  /** series per spectra space; an empty record renders an empty state */
  bySpace: Record<string, SpectrumSeries[]>
  defaultSpace?: string
  /** the saved filter set the medians describe, for the FixedSetNote (Filters → excluded does not act on it) */
  fixedSet?: string
}) {
  const spaces = Object.keys(bySpace)
  // one preprocessing is not a choice: the engine draws the control only with two or more
  const o = useChartOptions(id, [
    { key: 'space', label: 'Preprocessing', default: spaces.includes(defaultSpace) ? defaultSpace : spaces[0] ?? '', choices: spaces.map((s) => ({ value: s, label: label(PREPROCESSING, s) })) },
    { key: 'bands', label: 'IQR bands', toggle: true, default: true },
  ])
  const space = o.values.space as string
  const bands = o.values.bands as boolean
  const height = useFitHeight() ?? 380
  const available = bySpace[space] ?? []
  const display = useSpectrumDisplay(id, { sharedOnly: space === 'airspec' })
  const { drawn, controls, legend } = display.compare(available)

  return (
    <ChartFrame
      id={id}
      title={title}
      subtitle={subtitle}
      provenance={provenance}
      controls={<>{o.controls()}{controls}</>}
    >
      <div className="chart-wrap">
        {available.length === 0 ? (
          <Empty>No spectra exported for this space.</Empty>
        ) : (
          <SpectrumComparison display={display} height={height} yLabel={space === 'raw' ? 'Absorbance' : 'Baselined absorbance'}
            series={drawn.map((s) => ({ id: s.label, label: s.label, group: s.label, wn: s.wn, y: s.median, color: s.color, dash: s.dash, width: 1.8 }))}
            bands={bands ? drawn.map((s) => ({ id: s.label, group: s.label, wn: s.wn, lo: s.q25, hi: s.q75, color: s.color, opacity: 0.12 })) : []}
            background={({ x, iw, ih }) => MARKS.map((m) => {
              // The 1600 and 1720 markers sit close together, especially in the shared window.
              const at = x(m.wn)
              const roomRight = (m.wn === 2920 ? x(1720) - 24 : iw) - at - 4
              const left = m.wn === 1720 || !fitsWidth(m.label, roomRight, 10, 400, FONT.mono)
              const room = (left ? at : iw - at) - 4
              const text = m.wn === 1600 && !fitsWidth(m.label, room, 10, 400, FONT.mono) ? '~1600' : m.label
              return <Marker key={m.wn} orient="v" at={at} from={0} to={ih} label={text} color={INK.muted}
                labelSide={left ? 'left' : 'right'} labelDy={m.wn === 1600 && left ? 14 : 0} />
            })} />
        )}
        {legend}
        {fixedSet && <FixedSetNote what={fixedSet} />}
      </div>
    </ChartFrame>
  )
}
