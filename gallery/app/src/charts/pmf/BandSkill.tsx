import { useMemo, useRef } from 'react'
import { interpolateRgbBasis, line, scaleLinear, scaleSequential } from 'd3'
import { ChartFrame, Empty, Segmented } from '@/components/ChartFrame'
import { ChartGuide } from '@/components/ChartGuide'
import { ColorLegend } from '@/components/ColorLegend'
import { useDimensions } from '@/hooks/useGalleryData'
import { useTooltip } from '@/hooks/useTooltip'
import { useColourScheme } from '@/lib/colourSchemes'
import { useLoaded } from '@/lib/data'
import { fmt } from '@/lib/format'
import { FONT, INK } from '@/lib/theme'
import { useSearchParam } from '@/lib/url'

type Scores = { whole: number; windows: number[]; spread: number[] }
interface Skill { filters: number; windows: number[]; species: { field: string; group: string; n: number; known: number; shuffled: number; all: Scores; beyond: Scores }[]; spectrum: { wn: number[]; corrected: number[] } }
const load = () => import('@/lib/bandSkill.json').then(m => m.default as unknown as Skill)
const nameOf = (f: string) => f === 'HIPS BC' ? 'Black carbon' : f.replace(' (element)', '')
const modes = ['Beyond mass and lot', 'Everything'] as const
/** What absorbs in each window, in the order of `windows`. */
const holds = ['Sulfate, silicates, Teflon', 'Teflon, carbonate', 'Quartz, nitrate, carbonate', 'Clay', 'Silicates, nitrate, sulfate', 'Sulfate, Teflon', 'Nitrate', 'Ammonium, carbonate, C–H', 'Lignin, C=C', 'C=C, water', 'C=O', 'Weak bands of minerals and ammonium', 'CO₂ in the room',
  'Ammonium', 'C–H, ammonium', 'Ammonium', 'Ammonium, O–H', 'O–H, gypsum', 'Clay', 'Edge of the clay bands, water vapour']

/** How well each part of the spectrum predicts each species in months it was not fitted to. */
export function BandSkill() {
  const { data, error } = useLoaded('band-skill', load)
  return <ChartFrame id="bandskill" title="What can each part of the spectrum tell you?" source="gallery/app/src/charts/pmf/BandSkill.tsx"
    provenance="Public Addis FTIR scans and filter chemistry: gallery/data/export_spectral_methods.py."
    subtitle="Each cell predicts one species from one part of the spectrum, for months the prediction had not seen. Darker is better">
    {data ? <Grid data={data} /> : <Empty>{error || 'Loading the scores…'}</Empty>}
  </ChartFrame>
}

function Grid({ data }: { data: Skill }) {
  const [mode, setMode] = useSearchParam<typeof modes[number]>('skill.mode', modes[0], modes)
  const box = useRef<HTMLDivElement>(null), { width } = useDimensions(box), tip = useTooltip(box), palette = useColourScheme('bandskill', 'sequential')
  const color = useMemo(() => scaleSequential([0, 1], interpolateRgbBasis(palette.stops)).clamp(true), [palette.stops.join()]) // eslint-disable-line react-hooks/exhaustive-deps
  const small = width < 620, left = small ? 78 : 104, whole = small ? 34 : 52, right = width - whole - 8, n = data.windows.length - 1, top = 96, row = small ? 21 : 24
  // columns of equal width, high wavenumbers first, as spectra are drawn
  const order = Array.from({ length: n }, (_, i) => n - 1 - i), w = (right - left) / n
  const scores = (s: Skill['species'][number]) => mode === modes[0] ? s.beyond : s.all
  const inside = data.spectrum.wn.map((v, i) => ({ v, y: data.spectrum.corrected[i], c: order.findIndex(k => v >= data.windows[k] && v < data.windows[k + 1]) })).filter(d => d.c >= 0)
  const tall = scaleLinear([0, Math.max(...inside.map(d => d.y))], [70, 14])
  const xOf = (d: { v: number; c: number }) => { const k = order[d.c]; return left + w * (d.c + (data.windows[k + 1] - d.v) / (data.windows[k + 1] - data.windows[k])) }
  const best = (field: string) => { const s = scores(data.species.find(q => q.field === field)!), i = s.windows.indexOf(Math.max(...s.windows)); return { i, v: s.windows[i] } }
  const dust = best('Silicon'), ammonium = best('Ammonium')
  return <>
    <div className="frame-controls">
      <strong>Dust and ammonium can each be read from one narrow part ({fmt(dust.v, 2)} and {fmt(ammonium.v, 2)}). Copper cannot be read at all.</strong>
      <ChartGuide trigger="How to read this" heading="One small prediction per cell">
        <p>For every cell, a calculation learns one species from one part of the spectrum on some months. It then predicts the other months. 1 is a perfect prediction. 0 is no better than guessing the average. Values below 0 are shown as 0.</p>
        <p>“Beyond mass and lot” is the stricter test. A dirty filter has more of everything, and each batch of filters has its own Teflon. So PM2.5 mass and the filter lot are taken out first, and the score is for what is left. “Everything” leaves them in.</p>
        <p>The last column uses the whole spectrum.</p>
        <p>A good score does not mean the species itself absorbs there. Titanium and black carbon have no band of their own here. They are read through what travels with them. A species is really seen where its own bands are: silicon at the clay bands, ammonium near 3200 cm⁻¹, nitrate below 1500 cm⁻¹.</p>
        <p>With the species shuffled between filters, every score falls to about 0. The three ways of dealing out the months change a typical cell by a few hundredths. The curve on top is the average Addis spectrum after VIBES correction. Columns have equal width, so the scale is not even.</p>
      </ChartGuide>
    </div>
    <div className="frame-controls"><Segmented label="Score" options={modes} value={mode} onChange={setMode} /></div>
    <div ref={box} className="chart-wrap">
      <svg width={width} height={top + data.species.length * row + 52} fontFamily={FONT.family} fontSize={11.5} role="img" aria-label="Scores by species and part of the spectrum">
        <path d={line<typeof inside[number]>().x(xOf).y(d => tall(Math.max(0, d.y)))([...inside].reverse())! + `L${right},70 L${left},70 Z`} fill={INK.empty} stroke={INK.axis} strokeWidth={1.3} />
        <text x={left - 7} y={48} textAnchor="end" fill={INK.muted}>{small ? 'Mean' : 'Mean spectrum'}</text>
        <text x={right + 6 + whole / 2} y={top - 8} textAnchor="middle" fill={INK.text} fontWeight={600}>{small ? 'All' : 'Whole'}</text>
        {data.species.map((s, r) => { const q = scores(s), y = top + r * row, first = !r || data.species[r - 1].group !== s.group, edge = Math.max(...q.windows)
          return <g key={s.field}>
            {first && !!r && <line x1={8} x2={width - 2} y1={y - 1} y2={y - 1} stroke={INK.axis} />}
            <text x={left - 7} y={y + row / 2} dy=".35em" textAnchor="end" fill={INK.text}>{nameOf(s.field)}</text>
            {order.map((k, c) => { const v = q.windows[k]
              return <g key={k}><rect x={left + c * w} y={y} width={Math.max(1, w - 1)} height={row - 2} fill={color(Math.max(0, v))} {...tip.bind([nameOf(s.field) + ' from ' + data.windows[k + 1] + ' to ' + data.windows[k] + ' cm⁻¹', 'Score ' + fmt(v, 2) + ', ± ' + fmt(q.spread[k] / 2, 2), 'What absorbs here: ' + holds[k], s.n + ' filters'])} />
                {v === edge && v > .1 && <rect x={left + c * w + 1} y={y + 1} width={Math.max(1, w - 3)} height={row - 4} fill="none" stroke={INK.text} strokeWidth={1.8} pointerEvents="none" />}</g> })}
            <rect x={right + 6} y={y} width={whole} height={row - 2} fill={color(Math.max(0, q.whole))} {...tip.bind([nameOf(s.field) + ' from the whole spectrum', 'Score ' + fmt(q.whole, 2), 'Shuffled ' + fmt(s.shuffled, 2)])} />
            <text x={right + 6 + whole / 2} y={y + row / 2} dy=".3em" textAnchor="middle" fill={q.whole > .55 ? '#fff' : '#1c2733'} fontWeight={600} pointerEvents="none">{fmt(Math.max(0, q.whole), 2)}</text>
          </g> })}
        {[...order.map(k => k + 1), 0].map((k, c) => (!small && width > 820 || c % (small ? 4 : 2) === 0) && <text key={k} x={left + c * w} y={top + data.species.length * row + 14} textAnchor="middle" fill={INK.muted} fontSize={10.5}>{data.windows[k]}</text>)}
        <text x={(left + right) / 2} y={top + data.species.length * row + 34} textAnchor="middle" fill={INK.text} fontWeight={600}>Wavenumber (cm⁻¹)</text>
      </svg>
      {tip.node}
    </div>
    <div className="legend"><ColorLegend scale={color as unknown as { domain(): number[]; (v: number): string }} scheme={palette.scheme} label="Held-out R²" format={v => fmt(v, 1)} width={200} note="outline = best part" /></div>
  </>
}
