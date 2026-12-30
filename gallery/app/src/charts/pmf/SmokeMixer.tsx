import { useEffect, useMemo, useRef } from 'react'
import { area, line, scaleLinear } from 'd3'
import { ChartFrame, Empty, Segmented } from '@/components/ChartFrame'
import { ChartGuide } from '@/components/ChartGuide'
import { Key } from '@/components/Key'
import { ScrubField } from '@/components/ScrubField'
import { useDimensions } from '@/hooks/useGalleryData'
import { patterns } from '@/lib/fixedPmf'
import { useFixedPmf } from '@/lib/fixedPmfSession'
import { fmt } from '@/lib/format'
import { pmfColor } from '@/lib/pmfPaper'
import { bestMix, match, unit } from '@/lib/smokeStory'
import { FONT, INK } from '@/lib/theme'
import { useSearchParam } from '@/lib/url'

/** Try to build one factor's shape from the other four. */
export function SmokeMixer() {
  const { run, ensure, loading, progress, error } = useFixedPmf()
  useEffect(ensure, [ensure])
  return <ChartFrame id="smokemixer" title="Can you mix your own Charcoal?" source="gallery/app/src/charts/pmf/SmokeMixer.tsx"
    subtitle="Add up the other Addis factors and try to fill the outline of the one you chose"
    provenance="The five recovered Addis factors, computed in this browser from the public scans.">
    {run ? <Mixer grid={run.grid} profiles={run.profiles} /> : <Empty>{error || (loading ? progress || 'Preparing the Addis scans…' : 'Needs the public Addis scans')}</Empty>}
  </ChartFrame>
}

function Mixer({ grid, profiles }: { grid: Float64Array; profiles: Float64Array[] }) {
  const box = useRef<HTMLDivElement>(null), { width } = useDimensions(box)
  const [target, setTarget] = useSearchParam<string>('mixer.target', 'Charcoal', patterns)
  const [mix, setMix] = useSearchParam<string>('mixer.mix', '')
  const shapes = useMemo(() => profiles.map(unit), [profiles])
  const best = useMemo(() => shapes.map((s, i) => { const parts = shapes.filter((_, j) => j !== i), amounts = bestMix(s, parts); return { amounts: amounts.map(a => Math.round(100 * a)), match: match(s, parts, amounts) } }), [shapes])
  const t = patterns.indexOf(target), names = patterns.filter(p => p !== target), parts = shapes.filter((_, i) => i !== t)
  const given = mix.split(',').map(Number), own = mix !== '' && given.length === 4 && given.every(v => v >= 0 && v <= 150)
  const amounts = own ? given : best[t].amounts, now = match(shapes[t], parts, amounts.map(a => a / 100))
  const pick = (v: string) => { setTarget(v); setMix('') }
  // every fourth channel is enough for the screen; the model skips 2500 to 2300 cm⁻¹, so each side is drawn on its own
  const step = Array.from(grid.keys()).filter(i => i % 4 === 0), high = step.filter(i => grid[i] > 2400), low = step.filter(i => grid[i] < 2400)
  const small = width < 620, height = small ? 250 : 320, left = 14, split = left + (width - left - 20) * .6
  const span = (ids: number[]) => ids.map(i => grid[i])
  const xs = [scaleLinear([Math.max(...span(high)), Math.min(...span(high))], [left, split]), scaleLinear([Math.max(...span(low)), Math.min(...span(low))], [split + 14, width - 6])]
  const layers = amounts.map((_, j) => (i: number) => amounts.slice(0, j + 1).reduce((s, a, k) => s + a / 100 * parts[k][i], 0))
  const top = Math.max(...step.map(i => Math.max(shapes[t][i], layers[3](i)))) * 1.05, y = scaleLinear([0, top], [height - 34, 8])
  return <>
    <div className="frame-controls">
      <strong>{own ? 'Your mix fills ' + fmt(now, 0) + ' % of the ' + target + ' shape. The best possible is ' + fmt(best[t].match, 0) + ' %.'
        : 'The other four factors together make ' + fmt(best[t].match, 0) + ' % of the ' + target + ' shape.'}</strong>
      <ChartGuide trigger="Why this matters" heading="A shape that can be made from the others">
        <p>PMF explains each spectrum by adding up five shapes. If one shape can be made from the others, two different answers fit the same filter almost equally well.</p>
        <p>Charcoal is the easiest to copy, so the model can describe the same smoke with or without it.</p>
        <p>The number is 100 % less the squared misfit. Every shape starts at the same overall size, and 100 on a control means that size.</p>
        <p>Drag a number to change it, or click it to type.</p>
      </ChartGuide>
    </div>
    <div className="frame-controls">
      <Segmented label="Build" options={patterns} value={target} onChange={pick} optionLabel={p => p + ' · ' + fmt(best[patterns.indexOf(p)].match, 0) + ' %'} />
    </div>
    <div className="frame-controls smoke-mixer">
      {names.map((n, j) => <span key={n} className="control" style={{ ['--part' as string]: pmfColor(n) }}>{n}
        <ScrubField label={n} value={amounts[j]} min={0} max={150} step={1} width={110} onChange={v => setMix(amounts.map((a, k) => k === j ? Math.round(v) : a).join(','))} /></span>)}
      <button className="btn" onClick={() => setMix('')} disabled={!own}>Best mix</button>
      <button className="btn quiet" onClick={() => setMix('0,0,0,0')}>Empty</button>
    </div>
    <div ref={box} className="chart-wrap">
      <svg width={width} height={height} fontFamily={FONT.family} fontSize={11.5} role="img" aria-label={target + ' outline over the mixture of ' + names.map((n, j) => n + ' ' + amounts[j]).join(', ')}>
        {xs.map((x, s) => {
          const ids = s ? low : high
          return <g key={s}>
            {layers.map((f, j) => <path key={j} d={area<number>().x(i => x(grid[i])).y0(i => y(j ? layers[j - 1](i) : 0)).y1(i => y(f(i)))(ids)!} fill={pmfColor(names[j])} opacity={.8} />)}
            <path d={line<number>().x(i => x(grid[i])).y(i => y(shapes[t][i]))(ids)!} fill="none" stroke={INK.panel} strokeWidth={5} />
            <path d={line<number>().x(i => x(grid[i])).y(i => y(shapes[t][i]))(ids)!} fill="none" stroke={INK.text} strokeWidth={2.4} />
            <line x1={x.range()[0]} x2={x.range()[1]} y1={height - 34} y2={height - 34} stroke={INK.axis} />
            {x.ticks(small ? 3 : 6).map(v => <text key={v} x={x(v)} y={height - 20} textAnchor="middle" fill={INK.muted}>{v}</text>)}
          </g>
        })}
        <text x={width / 2} y={height - 4} textAnchor="middle" fontWeight={600} fill={INK.text}>Wavenumber (cm⁻¹)</text>
      </svg>
    </div>
    <Key items={[{ label: target + ', the shape to fill', color: INK.text, kind: 'line' }, ...names.map(n => ({ label: n, color: pmfColor(n), kind: 'square' as const }))]} />
  </>
}
