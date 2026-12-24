import { useMemo } from 'react'
import { scaleQuantize } from 'd3'
import { ChartGuide } from '@/components/ChartGuide'
import { Select, Segmented } from '@/components/Controls'
import { SpectrumModal } from '@/components/FilterSpectrumPlot'
import { HeatMatrix } from '@/components/HeatMatrix'
import { useSpectrumLegend } from '@/components/PmfSpectrumTools'
import { PmfSpectrumPlot } from '@/components/SpectrumPlot'
import { SpectrumFrame } from '@/components/SpectrumViewport'
import { useColourScheme } from '@/lib/colourSchemes'
import { fmt } from '@/lib/format'
import { chainRule, compareShapes, type Snapshot } from '@/lib/pmfCompare'
import { siteCodeColor } from '@/lib/siteColours'
import { spectrumLines } from '@/lib/spectra'
import { INK } from '@/lib/theme'
import type { MetaFile } from '@/lib/types'
import { useSearchParam } from '@/lib/url'

type Props = {
  codes: [string, string]; names: [string, string]; grid: number[]; list: Snapshot[]
  meta: MetaFile; initial?: string; onClose: () => void; onRepeated?: () => void
}

export function ProfilePair({ codes, names, grid, list, meta, initial, onClose, onRepeated }: Props) {
  const repeated = !!list[0]?.date, same = codes[0] === codes[1]
  const [requested, changeView] = useSearchParam<'both' | 'left' | 'right'>('pair.view', 'both', ['both', 'left', 'right'])
  const side = !repeated ? 'both' : same ? 'left' : requested
  const track = side === 'right' ? 'right' : 'left'
  const pos = track === 'left' ? 0 : 1
  const over = side !== 'both'
  const [factor, setFactor] = useSearchParam<string>('pair.factor', '1')
  const [date, setDate] = useSearchParam<string>('pair.date', '')
  const [base, setBase] = useSearchParam<string>('pair.baseline', '')
  const dates = list.map(s => s.date)
  const available = list.filter(s => s[track]).map(s => s.date)
  const chosen = available.includes(base) ? base : available[0]
  const start = Math.max(0, dates.indexOf(chosen))
  const history = useMemo(() => compareShapes(list, side, start), [list, side, start])
  const latest = history.filter(v => v.a && v.b).pop() ?? history.filter(v => v.a || v.b).pop()
  const selected = history.find(v => v.current.date === (date || initial)) ?? latest ?? history[history.length - 1]
  const { a, b, factors, current, reference, i } = selected
  const keys = factors.map((_, k) => String(k + 1))
  const f = Math.max(0, keys.indexOf(factor)), pair = factors[f]
  const left = codes[pos], right = over ? left : codes[1]
  const line1 = siteCodeColor(meta, left, INK.accent)
  const second = siteCodeColor(meta, right, INK.warn)
  const line2 = second !== line1 ? second : line1 === INK.accent ? INK.warn : INK.accent
  const lines = useMemo(() => {
    const rows = [a, b].flatMap((lib, k) => {
      const index = k ? pair?.right : pair?.left
      if (!lib || index == null || (k && same && !repeated)) return []
      const values = lib.profiles[index], max = Math.max(...values)
      return [{ label: (k ? right : left) + ' · F' + (index + 1) + (over ? k ? ' · Selected' : ' · Baseline' : ''),
        color: k ? line2 : line1, dash: k ? '6 3' : undefined, y: values.map(v => v / max) }]
    })
    return spectrumLines(grid, rows)
  }, [a, b, grid, pair, same, repeated, left, right, over, line1, line2])
  const { visible, dim, legend } = useSpectrumLegend('pair', lines)
  const palette = useColourScheme('pmfpair', 'sequential', 'Blues')
  const color = useMemo(() => scaleQuantize<string>().domain([0, 1]).range(palette.stops), [palette.stops.join()])
  const stepText = (k: number, row: typeof pair) => row.step ? 'Factor ' + keys[k] + ' label carried from ' + dates[row.step.from] + ' at cosine ' +
    fmt(row.step.cosine, 3) + (row.step.weak ? ' · weak step' : '') + (row.step.ambiguous ? ' · ambiguous step' : '') : null
  const breaks = history.flatMap(({ factors }, c) => factors.flatMap((v, r) => v.broken ? [[r, c]] : []))
  const badge = (lib: typeof a, code: string, n: number) => code + ' · ' + n + (lib ?
    ' trained' + (lib.trials[lib.best].plateau ? '' : ' · sweep cap') : ' earlier · no fit')
  const title = same ? names[0] + ' profiles' : names.join(' ↔ ')
  return <SpectrumModal title={title} id={repeated ? 'Profiles by test window' : 'Single split · training profiles'} onClose={onClose}>
    <div className="frame-controls pmf-pair-tools">
      {repeated && !same && <Segmented label="Compare" value={side} onChange={changeView}
        options={['both','left','right'] as const} optionLabel={v => v === 'both' ? 'Across sites' : codes[v === 'left' ? 0 : 1] + ' over time'} />}
      {!!keys.length && <Segmented label="Factor" options={keys} value={keys[f]} onChange={setFactor} />}
      {onRepeated && <button className="btn" onClick={onRepeated}>Compare over time</button>}
      <ChartGuide trigger="How factors match" heading="Matching spectral shapes">
        <p>Each site learns its own numbered factors. We pair each factor once, maximizing the total cosine similarity across all fitted channels. A cosine of 1 means identical shapes after scaling. The original factor numbers appear in the legend.</p>
        <p>A factor’s label is carried from each window to the next by matching the site’s library to its previous one, so a refit that barely changes keeps its labels. An orange bar marks a step where the label is uncertain: the two shapes match below cosine {chainRule.cosine.toFixed(2)}, or trading labels with another factor would cost less than {chainRule.margin.toFixed(2)} of cosine. Read a factor across a bar with care.</p>
        <p>Across sites, each window’s two libraries are matched one to one. Over time compares the labelled factor with itself in a chosen baseline, and the tooltip says when another factor has become the closer match. Test dates identify the training cutoff. Later fits may reuse many of the same filters.</p>
        <p>Each line is scaled to its own peak. Zooming, shading and hiding lines leave scores unchanged. A match can be ambiguous and cannot establish source identity. Blank weights change test amplitudes only.</p>
      </ChartGuide>
    </div>
    {repeated && <div className="frame-controls pmf-pair-tools">
      {over && !!available.length && <Select label="Baseline" options={available} value={chosen} onChange={setBase} />}
      <button className="btn" disabled={!i} onClick={() => setDate(dates[i - 1])}>Previous window</button>
      <Select label="Test start" options={dates} value={current.date} onChange={setDate} />
      <button className="btn" disabled={i === dates.length - 1} onClick={() => setDate(dates[i + 1])}>Next window</button>
      <span className="frame-readout">Train before {current.cutoff}</span>
    </div>}
    <div className="connected-readout">
      <strong>{pair?.cosine == null || (same && !repeated) ? 'Individual profiles' : 'Cosine ' + fmt(pair.cosine, 3)}</strong>
      <span>{over && reference.date + ' · '}{badge(a, left, reference.counts[pos])}</span>
      {(!same || repeated) && <span>{over && current.date + ' · '}{badge(b, right, current.counts[over ? pos : 1])}</span>}
      {repeated && pair?.step && <span>{pair.broken ? <strong>Label break · </strong> : null}Step from {dates[pair.step.from]} at cosine {fmt(pair.step.cosine, 3)}</span>}
    </div>
    {lines.length ? <SpectrumFrame id="networkpmf" inline expanded>
      {lines.some(visible) ? <PmfSpectrumPlot height={Math.max(220, Math.min(400, globalThis.innerHeight - (repeated ? 510 : 310)))}
        series={lines.filter(visible)} dim={dim} hover="readout" includeZero yLabel="Relative to peak" />
        : <p className="chart-note">Choose a trace below to show it.</p>}
      {legend}
    </SpectrumFrame> : <p className="chart-note">No library for this selection. Choose another window or site.</p>}
    {repeated && !!keys.length && <div className="pmf-pair-history">
      <div className="frame-controls"><strong>Shape similarity by test window</strong>
        <span className="frame-readout">Select a cell to inspect its spectra · Darker means closer · A dash means no pair</span></div>
      <HeatMatrix keyboard center pinRowLabels hover="cross" ariaLabel="Shape similarity by test window"
        rows={keys.map(k => 'F' + k)} columns={dates} rowHeader="Factor" colLabels="rotate" labelSize={10}
        color={color} cellWidth={[26, 51]} cellHeight={20} gap={1} radius={2}
        onCell={(r, c) => { setFactor(keys[r]); setDate(dates[c]) }}
        cell={(r, c) => {
          const match = history[c].factors[r], value = match.cosine
          return { value, label: value == null ? '–' : fmt(value, 2), stroke: r === f && c === i ? INK.accent : undefined,
            strokeWidth: r === f && c === i ? 2.5 : undefined, tip: [dates[c] + ' · Factor ' + keys[r],
              value == null ? 'No paired fit' : left + ' F' + (match.left! + 1) + ' ↔ ' + right + ' F' + (match.right! + 1) + ' · ' + fmt(value, 4),
              ...(match.closest != null ? ['The baseline now resembles factor ' + keys[match.closest] + ' more'] : []),
              ...[stepText(r, match)].flatMap(t => t ? [t] : [])] }
        }}
        legendItems={breaks.length ? [{ label: 'Label uncertain from here', color: INK.warn, kind: 'bar' }] : undefined}>
        {m => <g data-label-breaks={breaks.length} pointerEvents="none">{breaks.map(([r, c]) =>
          <line key={r + ':' + c} x1={m.x(c) - .5} x2={m.x(c) - .5} y1={m.y(r) + 1} y2={m.y(r) + m.cellH - 2} stroke={INK.warn} strokeWidth={3} />)}</g>}
      </HeatMatrix>
    </div>}
  </SpectrumModal>
}
