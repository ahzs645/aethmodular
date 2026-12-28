import { useEffect, useMemo } from 'react'
import { scaleQuantize } from 'd3'
import { ChartFrame, Empty, Segmented } from '@/components/ChartFrame'
import { ChartGuide } from '@/components/ChartGuide'
import { DataTable } from '@/components/DataTable'
import { HeatMatrix } from '@/components/HeatMatrix'
import { Key } from '@/components/Key'
import { SpectrumPlot } from '@/components/SpectrumPlot'
import { useColourScheme } from '@/lib/colourSchemes'
import { useLoaded } from '@/lib/data'
import { patterns } from '@/lib/fixedPmf'
import { useFixedPmf } from '@/lib/fixedPmfSession'
import { fmt } from '@/lib/format'
import { pmfColor } from '@/lib/pmfPaper'
import { loadSmokeReferences, scoreSmokes } from '@/lib/smokeShapes'
import { INK } from '@/lib/theme'
import { useSearchParam } from '@/lib/url'

const measures = ['Similarity', 'Mixture'] as const
const columns = patterns.map(p => ({ key: p, label: p }))

/** Laboratory smoke of known origin beside the five Addis factors. */
export function SmokeShapes() {
  const { run, ensure, loading, progress, error } = useFixedPmf()
  useEffect(ensure, [ensure])
  const refs = useLoaded('smokereferences', loadSmokeReferences)
  const [measure, setMeasure] = useSearchParam<typeof measures[number]>('smoke.measure', measures[0], measures)
  const [factor, setFactor] = useSearchParam<string>('smoke.factor', 'Charcoal', patterns)
  const [label, setLabel] = useSearchParam<string>('smoke.lab', 'Fresh wood smoke')
  const palette = useColourScheme('smokeshapes', 'sequential', 'Blues')
  const mixture = measure === 'Mixture'
  const color = useMemo(() => scaleQuantize<string>().domain(mixture ? [0, 100] : [0.4, 1]).range(palette.stops), [mixture, palette.stops.join()])
  const rows = useMemo(() => run && refs.data ? scoreSmokes(refs.data, run.grid, run.profiles) : null, [run, refs.data])
  const show = (v: number) => mixture ? fmt(v, 0) : fmt(v, 2)
  const body = () => {
    if (!rows || !run) return <Empty>{error || refs.error || (loading ? progress || 'Preparing the Addis scans…' : 'Needs the public Addis scans')}</Empty>
    const row = Math.max(0, rows.findIndex(r => r.label === label)), col = patterns.indexOf(factor), smoke = rows[row]
    const profile = run.profiles[col], top = Math.max(...profile), smokeTop = Math.max(...smoke.y), wn = Array.from(run.grid)
    // the model skips 2500 to 2300 cm⁻¹, so the lines break there
    const gap = (grid: ArrayLike<number>, y: number[]) => y.map((v, i) => i && Math.abs(grid[i] - grid[i - 1]) > 100 ? NaN : v)
    const lines = [
      { id: 'factor', label: factor + ' factor', wn, y: gap(wn, Array.from(profile, v => v / top)), color: pmfColor(factor), dash: undefined },
      { id: 'smoke', label: smoke.label, wn: refs.data!.grid, y: gap(refs.data!.grid, smoke.y.map(v => v / smokeTop)), color: INK.text, dash: '6 3' },
    ].map(l => ({ ...l, role: 'line' as const, width: 2 }))
    const spread = (i: number, j: number) => {
      const v = rows[i].runs.map(r => (mixture ? r.mix : r.cosine)[j])
      return show(Math.min(...v)) + ' to ' + show(Math.max(...v))
    }
    return <>
      <HeatMatrix ariaLabel={mixture ? 'Factor mixture nearest to each smoke' : 'Similarity of each smoke to each factor'} columns={columns} color={color} keyboard center
        rows={rows.map(r => ({ key: r.label, label: r.label, suffix: 'n=' + r.runs.length }))} focusCell={[row, col]} maxLabelWidth={215} cellWidth={[52, 118]} cellHeight={28}
        gap={2} radius={2} rowLabelAlign="start" pinRowLabels colLabels="wrap" format={show} onCell={(i, j) => { setLabel(rows[i].label); setFactor(patterns[j]) }}
        cell={(i, j) => {
          const v = (mixture ? rows[i].mix : rows[i].cosine)[j], here = i === row && j === col
          return { value: v, stroke: here ? INK.accent : undefined, strokeWidth: here ? 2.5 : undefined,
            tip: [rows[i].label + ' · ' + patterns[j], (mixture ? 'Part of the mixture, % · ' : 'Similarity · ') + show(v), 'Runs from ' + spread(i, j)] }
        }}
        legend={{ scheme: palette.scheme, label: mixture ? 'Part of the nearest mixture (%)' : 'Similarity (cosine)', width: 190, ticks: 5, format: show }} />
      <p className="chart-note">Click a cell to lay the two shapes over each other.</p>
      <h3>{smoke.label} and the {factor} factor</h3>
      <SpectrumPlot series={lines} height={270} yLabel="Relative to peak" yFormat={v => v.toFixed(1)} includeZero hover="readout" />
      <Key items={lines.map(l => ({ label: l.label, color: l.color, kind: l.dash ? 'dash' as const : 'line' as const }))} />
      <DataTable rows={rows} rowKey={r => r.label} highlight={r => r.label === smoke.label} columns={[
        { key: 'smoke', label: 'Smoke', value: r => r.label },
        ...patterns.map((p, j) => ({ key: p, label: p, num: true, value: (r: typeof rows[number]) => show((mixture ? r.mix : r.cosine)[j]) + ' (' + spread(rows.indexOf(r), j) + ')' })),
      ]} />
    </>
  }
  return <ChartFrame id="smokeshapes" title="Which smoke do the factors look like?" source="gallery/app/src/charts/pmf/SmokeShapes.tsx"
    subtitle="Laboratory smoke spectra of known origin against the five recovered Addis factors"
    provenance="Laboratory spectra: Yazdani et al. (2021), doi.org/10.5281/zenodo.4882967, and Li et al. (2024), doi.org/10.5281/zenodo.10970006, both CC BY 4.0. gallery/data/export_smoke_references.py.">
    <div className="frame-controls">
      <strong>{mixture ? 'As wood smoke ages, its nearest mixture moves from Charcoal to Wood Burning.'
        : 'Of these smokes, fresh wood smoke is the most like the Charcoal factor. Charcoal smoke is the least like it.'}</strong>
      <Segmented label="Show" options={measures} value={measure} onChange={setMeasure} />
      <ChartGuide trigger="How far this goes" heading="Reading the comparison">
        <p>This is a hypothesis. It has not been checked with the authors of the factors, and the names on this page stay as published.</p>
        <p>Similarity compares two shapes. 1 means identical. Mixture finds the combination of all five factors nearest to each smoke.</p>
        <p>In four chamber runs, wood smoke was sampled fresh and again after ageing. Its mixture moves from Charcoal to Wood Burning in every run. The two factors may be fresher and older smoke instead of two fuels.</p>
        <p>Aged coal smoke moves towards Wood Burning as well, so that factor may mark ageing more than wood.</p>
        <p>The Charcoal factor is a general organic shape. Kerosene and coal smoke resemble it too, so a high similarity does not prove a source.</p>
        <p>None of the fuels were Ethiopian. Each laboratory corrected its own baselines, and only means are public for the stove tests, by test phase.</p>
      </ChartGuide>
    </div>
    {body()}
  </ChartFrame>
}
