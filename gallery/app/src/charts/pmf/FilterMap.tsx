import { useEffect, useMemo, useRef } from 'react'
import { brush as d3brush, curveCatmullRomClosed, extent, interpolateRgbBasis, line, polygonHull, quantileSorted, scaleLinear, scaleSequential, select, symbol, symbolDiamond, type D3BrushEvent } from 'd3'
import { ChartFrame, Empty, Segmented } from '@/components/ChartFrame'
import { ChartGuide } from '@/components/ChartGuide'
import { ColorLegend } from '@/components/ColorLegend'
import { Select, Toggle } from '@/components/Controls'
import { DataTable } from '@/components/DataTable'
import { Key } from '@/components/Key'
import { useDimensions } from '@/hooks/useGalleryData'
import { useTooltip } from '@/hooks/useTooltip'
import { useAddisFilters, type AddisSpectra } from '@/lib/addisFilters'
import { styleBrush } from '@/lib/brush'
import { useColourScheme } from '@/lib/colourSchemes'
import { useLoaded } from '@/lib/data'
import { binning, kinds, level, measured, measures, meanOf, tie, valueOf, type AddisFilter, type Order } from '@/lib/everyFilter'
import { patterns } from '@/lib/fixedPmf'
import { useFixedPmf } from '@/lib/fixedPmfSession'
import { fmt } from '@/lib/format'
import { dotFill, dotRim, PinRing, useHighlight } from '@/lib/highlight'
import { pmfColor } from '@/lib/pmfPaper'
import { loadSmokeReferences, resample } from '@/lib/smokeShapes'
import { FONT, INK } from '@/lib/theme'
import { useSearchParam } from '@/lib/url'
import { placeLabels } from '@/pages/experimental/shared'
import { dayText, shareText } from './EveryFilter'

const source = 'gallery/app/src/charts/pmf/FilterMap.tsx'
const provenance = 'Public Addis FTIR scans and filter records, worked out in this browser with the recovered factors.'
const months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
const colourings = ['Largest factor', 'Lignin peak', 'Potassium', 'Black carbon'] as const
const main = (f: AddisFilter) => f.share.indexOf(Math.max(...f.share))

/** Filters placed by how alike their spectra are, with the factors, the year's path and laboratory smokes on the same map. */
export function FilterMap() {
  const { data, message } = useAddisFilters()
  return <ChartFrame id="filtermap" title="A map of Addis air" source={source} provenance={provenance + ' Laboratory smokes: gallery/data/export_smoke_references.py.'}
    subtitle="Each dot is one filter. Filters with similar spectra sit close together. Drag a box around some to see what sets them apart">
    {data ? <Map data={data} /> : <Empty>{message}</Empty>}
  </ChartFrame>
}

function Map({ data }: { data: AddisSpectra }) {
  const box = useRef<HTMLDivElement>(null), { width } = useDimensions(box), tip = useTooltip(box), layer = useRef<SVGGElement>(null)
  const { run } = useFixedPmf(), { focusId, pinnedId, setHover, openSample, selected, setSelected } = useHighlight(data.ids)
  const [by, setBy] = useSearchParam<typeof colourings[number]>('map.colour', colourings[0], colourings)
  const [year, setYear] = useSearchParam<string>('map.year', '1', ['0', '1']), [factors, setFactors] = useSearchParam<string>('map.factors', '1', ['0', '1']), [lab, setLab] = useSearchParam<string>('map.lab', '0', ['0', '1'])
  const refs = useLoaded(lab === '1' ? 'smoke-references' : null, loadSmokeReferences)
  const palette = useColourScheme('filtermap', 'sequential')
  const dots = useMemo(() => data.filters.map(f => ({ f, ...data.map.place(f.shape) })), [data])
  const corners = useMemo(() => data.factors.map((s, i) => ({ name: patterns[i], ...data.map.place(s), away: data.map.away(s) })), [data])
  const path = useMemo(() => months.map((m, i) => { const own = dots.filter(d => d.f.month === i + 1); return { m, n: own.length, x: own.reduce((s, d) => s + d.x, 0) / own.length, y: own.reduce((s, d) => s + d.y, 0) / own.length } }).filter(m => m.n), [dots])
  const smokes = useMemo(() => {
    if (!refs.data || !run) return []
    const bins = binning(run.grid, 5)
    return refs.data.smokes.map(s => { const shape = level(resample(refs.data!.grid, meanOf(s.runs.map(r => r.y)), run.grid), bins); return { label: s.label, ...data.map.place(shape), away: data.map.away(shape) } })
  }, [refs.data, run, data])
  const wide = width > 780, side = Math.min(560, wide ? width * .52 : width), pad = 16
  const shown = [...dots, ...(factors === '1' ? corners : []), ...(lab === '1' ? smokes : [])]
  // one scale for both directions, so a distance means the same everywhere
  const [x0, x1] = extent(shown, d => d.x) as [number, number], [y0, y1] = extent(shown, d => d.y) as [number, number], reach = Math.max(x1 - x0, y1 - y0) * 1.12
  const mx = (x0 + x1) / 2, my = (y0 + y1) / 2, x = scaleLinear([mx - reach / 2, mx + reach / 2], [pad, side - pad]), y = scaleLinear([my - reach / 2, my + reach / 2], [side - pad, pad])
  const values = by === colourings[0] ? null : dots.map(d => valueOf(d.f, by as Order, () => 0)), sorted = (values ?? []).filter((v): v is number => v !== null).sort((a, b) => a - b)
  const stops = palette.stops.slice(2), color = scaleSequential([quantileSorted(sorted, .02) ?? 0, quantileSorted(sorted, .95) ?? 1], interpolateRgbBasis(stops)).clamp(true)
  const fill = (d: typeof dots[number], i: number) => values ? values[i] === null ? INK.neutral : color(values[i]!) : pmfColor(patterns[main(d.f)])
  const picked = selected ? dots.filter(d => selected.has(d.f.id)) : [], own = picked.length >= 3 && picked.length < dots.length - 3
  const groups = own ? [{ label: 'Your ' + picked.length + ' filters', filters: picked.map(d => d.f) }, { label: 'The other ' + (dots.length - picked.length), filters: dots.filter(d => !selected!.has(d.f.id)).map(d => d.f) }]
    : [{ label: 'Nov–Jan', filters: data.filters.filter(f => [11, 12, 1].includes(f.month)) }, { label: 'Jul–Sep', filters: data.filters.filter(f => [7, 8, 9].includes(f.month)) }]
  const scales = [x(0), x(1), y(0), y(1)].join()
  useEffect(() => {
    if (!layer.current) return
    const g = select(layer.current), b = d3brush<unknown>().extent([[0, 0], [side, side]]).on('end', (e: D3BrushEvent<unknown>) => {
      if (!e.sourceEvent) return
      if (!e.selection) { setSelected(null); return }
      const [[a, c], [bx, d]] = e.selection as [[number, number], [number, number]]
      setSelected(new Set(dots.filter(p => x(p.x) >= a && x(p.x) <= bx && y(p.y) >= c && y(p.y) <= d).map(p => p.f.id)))
      g.call(b.move, null)
    })
    g.call(b); styleBrush(g)
    return () => { g.on('.brush', null); g.selectAll('*').remove() }
  }, [dots, side, scales]) // eslint-disable-line react-hooks/exhaustive-deps
  const others = corners.filter(c => c.name !== 'Charcoal'), hull = polygonHull(corners.map(c => [c.x, c.y])), charcoal = corners[patterns.indexOf('Charcoal')]
  const inside = !!hull && !hull.some(p => p[0] === charcoal.x && p[1] === charcoal.y)
  const labels = placeLabels([...(factors === '1' ? corners.map(c => ({ key: c.name, x: x(c.x), y: y(c.y), r: 9, text: c.name, bold: true })) : []), ...(year === '1' ? path.map(p => ({ key: p.m, x: x(p.x), y: y(p.y), r: 3, text: p.m, bold: true })) : []),
    ...(lab === '1' ? smokes.map(s => ({ key: s.label, x: x(s.x), y: y(s.y), r: 5, text: s.label, bold: false })) : [])], side, side)
  const diamond = symbol(symbolDiamond, 190)()!, small = symbol(symbolDiamond, 70)()!
  return <>
    <div className="frame-controls">
      <strong>The months move around the map in a yearly loop.{inside ? ' Charcoal lies inside the outline of the other four factors, which can imitate it.' : ''}</strong>
      <ChartGuide trigger="How to read this" heading="A map made from spectra">
        <p>Only distance matters here. Two dots are close when their spectra look alike. The two directions are the ones that keep most of the differences: {fmt(100 * (data.map.kept[0] + data.map.kept[1]), 0)} % of them. They have no unit.</p>
        <p>The diamonds are the five PMF factors. A mixture of factors always lies between them, inside the outline. A factor that stands far from every dot is never seen alone. One inside the outline of the others may be made from them. A flat map cannot prove that, so the mixer at the end of this page measures it.</p>
        <p>Dots outside the outline hold something the five factors do not explain.</p>
        <p>The dark line joins the averages of the 12 calendar months. All years are pooled.</p>
        <p>Drag a box around any dots. The panel beside the map then compares them with all others, and the charts on this page mark them.</p>
        <p>“Laboratory smokes” adds smokes measured in other studies. Much of their shape lies off this map, so their place is only a rough guide. The label card gives the part that is missing.</p>
      </ChartGuide>
    </div>
    <div className="frame-controls">
      <Select label="Colour" value={by} options={[...colourings]} onChange={v => setBy(v as typeof by)} />
      <Toggle label="Year path" checked={year === '1'} onChange={v => setYear(v ? '1' : '0')} />
      <Toggle label="Factors" checked={factors === '1'} onChange={v => setFactors(v ? '1' : '0')} />
      <Toggle label="Laboratory smokes" checked={lab === '1'} onChange={v => setLab(v ? '1' : '0')} />
      {!!picked.length && <button className="btn" onClick={() => setSelected(null)}>Clear {picked.length} selected</button>}
    </div>
    <div ref={box} className="chart-wrap filter-map">
      <svg width={side} height={side} fontFamily={FONT.family} role="group" aria-label={'Map of ' + dots.length + ' Addis filters by similarity of their spectra'}>
        <rect width={side} height={side} rx={6} fill={INK.empty} opacity={.55} />
        <g ref={layer} className="brush-layer" />
        {factors === '1' && <path d={'M' + polygonHull(others.map(c => [x(c.x), y(c.y)]))!.map(p => p.join()).join('L') + 'Z'} fill="none" stroke={INK.muted} strokeDasharray="5 4" pointerEvents="none" />}
        {dots.map((d, i) => {
          const off = own && !selected!.has(d.f.id), on = focusId === d.f.id
          return <circle key={d.f.id} cx={x(d.x)} cy={y(d.y)} r={on ? 7 : 4.2} fill={fill(d, i)} {...(off ? { fillOpacity: .15 } : dotFill('standard'))} {...dotRim()} {...(own && !off ? { stroke: INK.text, strokeWidth: 1 } : {})} {...(on ? { stroke: INK.text, strokeWidth: 2 } : {})} style={{ cursor: 'pointer' }}
            onMouseMove={e => { setHover(d.f.id); tip.show(e, [dayText(d.f.date), shareText(d.f), ...(values ? [by + ' ' + (values[i] === null ? 'not measured' : fmt(values[i]!, 2))] : [])]) }} onMouseLeave={() => { setHover(null); tip.hide() }} onClick={e => { e.stopPropagation(); openSample(d.f.id) }} />
        })}
        {dots.filter(d => d.f.id === pinnedId).map(d => <PinRing key="pin" cx={x(d.x)} cy={y(d.y)} r={4.2} />)}
        {year === '1' && <g>
          <path d={line<typeof path[number]>().x(p => x(p.x)).y(p => y(p.y)).curve(curveCatmullRomClosed)(path)!} fill="none" stroke={INK.panel} strokeWidth={5} opacity={.8} pointerEvents="none" />
          <path d={line<typeof path[number]>().x(p => x(p.x)).y(p => y(p.y)).curve(curveCatmullRomClosed)(path)!} fill="none" stroke={INK.text} strokeWidth={1.8} pointerEvents="none" />
          {path.map(p => <circle key={p.m} cx={x(p.x)} cy={y(p.y)} r={3.4} fill={INK.text} {...tip.bind([p.m, 'Average of ' + p.n + ' filters, all years'])} />)}
        </g>}
        {factors === '1' && corners.map(c => <path key={c.name} transform={`translate(${x(c.x)},${y(c.y)})`} d={diamond} fill={pmfColor(c.name)} stroke={INK.text} strokeWidth={1.5} {...tip.bind([c.name, 'PMF factor', fmt(100 * c.away, 0) + ' % of its difference from the average filter lies off this map'])} />)}
        {lab === '1' && smokes.map(s => <path key={s.label} transform={`translate(${x(s.x)},${y(s.y)})`} d={small} fill={INK.panel} stroke={INK.text} strokeWidth={1.6} {...tip.bind([s.label, 'Laboratory, other studies', fmt(100 * s.away, 0) + ' % of its difference from the average filter lies off this map'])} />)}
        <g pointerEvents="none" fontSize={11.5}>{labels.map(l => <g key={l.key}>{l.leader && <line x1={l.ax} y1={l.ay} x2={l.lx} y2={l.ly} stroke={INK.muted} />}
          <text x={l.tx} y={l.ty} dy=".35em" textAnchor={l.anchor} fontWeight={l.bold ? 600 : 400} fill={INK.text} stroke={INK.panel} strokeWidth={3} paintOrder="stroke">{l.text}</text></g>)}</g>
      </svg>
      <Compare data={data} groups={groups} width={wide ? width - side - 24 : width} />
      {tip.node}
    </div>
    {values ? <div className="legend"><ColorLegend scale={color as unknown as { domain(): number[]; (v: number): string }} scheme={palette.scheme} label={by + (by === 'Lignin peak' ? ', height per m³ of air' : ', µg/m³')} /></div>
      : <Key items={patterns.filter((_, i) => dots.some(d => main(d.f) === i)).map(p => ({ label: 'Mostly ' + p, color: pmfColor(p) }))} />}
  </>
}

/** Two groups of filters: their mean spectra over each other, and their mean factors. */
function Compare({ data, groups, width }: { data: AddisSpectra; groups: { label: string; filters: AddisFilter[] }[]; width: number }) {
  const colors = [INK.accent, INK.warn], height = 250, all = data.wn.map((_, i) => i).filter(i => data.wn[i] < 3720), parts = [all.filter(i => i >= data.cut), all.filter(i => i < data.cut)]
  const means = groups.map(g => meanOf(g.filters.map(f => f.shape))), top = Math.max(...means.flatMap(m => all.map(i => m[i]))), y = scaleLinear([0, top * 1.05], [height - 36, 10])
  const split = width * .6, xs = parts.map((p, i) => scaleLinear([data.wn[p[p.length - 1]], data.wn[p[0]]], i ? [split + 12, width - 6] : [6, split]))
  const shares = groups.map(g => patterns.map((_, i) => g.filters.reduce((s, f) => s + f.share[i], 0) / g.filters.length))
  const facts = [{ k: 'Lignin peak', o: 'Lignin peak' as Order, unit: '' }, { k: 'Potassium', o: 'Potassium' as Order, unit: 'µg/m³' }, { k: 'Black carbon', o: 'Black carbon' as Order, unit: 'µg/m³' }]
  const mean = (g: AddisFilter[], o: Order) => { const v = g.map(f => valueOf(f, o, () => 0)).filter((n): n is number => n !== null); return v.reduce((a, b) => a + b, 0) / v.length }
  return <div className="filter-compare">
    <h3>{groups[0].label} and {groups[1].label.toLowerCase().startsWith('the') ? groups[1].label.toLowerCase() : groups[1].label}</h3>
    <svg width={width} height={height} fontFamily={FONT.family} fontSize={11} role="img" aria-label={'Mean spectra of ' + groups.map(g => g.label).join(' and ')}>
      {parts.map((p, s) => <g key={s}>
        <line x1={xs[s].range()[0]} x2={xs[s].range()[1]} y1={y(0)} y2={y(0)} stroke={INK.axis} />
        {means.map((m, k) => <path key={k} d={line<number>().x(i => xs[s](data.wn[i])).y(i => y(Math.max(0, m[i])))(p)!} fill="none" stroke={colors[k]} strokeWidth={2} strokeDasharray={k ? '6 3' : undefined} />)}
        {xs[s].ticks(width < 420 ? 3 : 5).map(v => <text key={v} x={xs[s](v)} y={height - 21} textAnchor="middle" fill={INK.muted}>{v}</text>)}
      </g>)}
      <text x={width / 2} y={height - 5} textAnchor="middle" fill={INK.text} fontWeight={600}>Wavenumber (cm⁻¹)</text>
    </svg>
    <Key items={groups.map((g, i) => ({ label: g.label, color: colors[i], kind: i ? 'dash' as const : 'line' as const }))} />
    {groups.map((g, k) => <div key={g.label} className="filter-shares"><span>{g.label}</span>
      <svg width={Math.max(120, width - 130)} height={18} role="img" aria-label={g.label + ': ' + patterns.map((p, i) => p + ' ' + fmt(100 * shares[k][i], 0) + ' %').join(', ')}>
        {patterns.map((p, i) => <rect key={p} x={(width - 130) * shares[k].slice(0, i).reduce((a, b) => a + b, 0)} width={Math.max(0, (width - 130) * shares[k][i] - 1)} height={18} fill={pmfColor(p)} />)}
      </svg></div>)}
    <DataTable rows={[...patterns.map((p, i) => ({ k: p, v: shares.map(s => fmt(100 * s[i], 0) + ' %') })), ...facts.map(f => ({ k: f.k + (f.unit ? ', ' + f.unit : ''), v: groups.map(g => fmt(mean(g.filters, f.o), 2)) }))]} rowKey={r => r.k}
      columns={[{ key: 'k', label: 'Mean', value: r => r.k }, { key: 'a', label: groups[0].label, num: true, value: r => r.v[0] }, { key: 'b', label: groups[1].label, num: true, value: r => r.v[1] }]} />
  </div>
}

const bases = ['Amounts', 'Within each month'] as const
/** Every measured species placed by how closely it follows one factor and another. */
export function FactorTies() {
  const { data, message } = useAddisFilters()
  return <ChartFrame id="factorties" title="What goes with each factor?" source={source} provenance={provenance}
    subtitle="Every measurement placed by how closely it follows two factors. Above the diagonal it follows the upper factor more, below it the other">
    {data ? <Ties data={data} /> : <Empty>{message}</Empty>}
  </ChartFrame>
}
const kindColors = (): Record<typeof kinds[number], string> => ({ Carbon: INK.text, 'Organic groups': INK.accent, Ions: INK.good, Dust: '#b07d3c', Metals: INK.muted, 'Lignin peak': INK.warn })

function Ties({ data }: { data: AddisSpectra }) {
  const box = useRef<HTMLDivElement>(null), { width } = useDimensions(box), tip = useTooltip(box)
  const [xf, setX] = useSearchParam<string>('ties.x', 'Charcoal', patterns), [yf, setY] = useSearchParam<string>('ties.y', 'Wood Burning', patterns)
  const [basis, setBasis] = useSearchParam<typeof bases[number]>('ties.basis', bases[0], bases), [soot, setSoot] = useSearchParam<string>('ties.soot', '1', ['0', '1'])
  const points = useMemo(() => {
    const at = (get: (f: AddisFilter) => number | null) => {
      const [x, y] = [xf, yf].map(k => tie(data.filters.map(f => ({ a: get(f), b: f.mass[patterns.indexOf(k)], month: f.date.slice(0, 7) })), basis === bases[1]))
      return x && y ? { x: x.r, y: y.r, n: x.n } : null
    }
    return { species: measures.flatMap(m => { const p = at(f => measured(f, m.field)); return p ? [{ ...m, ...p }] : [] }),
      hours: Array.from({ length: 24 }, (_, h) => h).flatMap(h => { const p = at(f => f.soot?.[(h + 15) % 24] ?? null); return p ? [{ h, ...p }] : [] }) }
  }, [data, xf, yf, basis])
  const side = Math.min(620, width), m = { l: 54, b: 46, t: 12, r: 12 }, all = [...points.species, ...points.hours]
  const lo = Math.floor(Math.min(...all.flatMap(p => [p.x, p.y])) * 5 - .2) / 5, hi = Math.ceil(Math.max(...all.flatMap(p => [p.x, p.y])) * 5 + .2) / 5
  const x = scaleLinear([lo, hi], [m.l, side - m.r]), y = scaleLinear([lo, hi], [side - m.b, m.t]), colors = kindColors()
  const plotted = { w: side - m.l - m.r, h: side - m.t - m.b }
  const lean = [...points.species].sort((a, b) => (b.y - b.x) - (a.y - a.x))
  // a phone has room for the ends of the list only; the table names the rest
  const ends = lean.filter((p, i) => i < 4 || i > lean.length - 5 || p.kind === 'Lignin peak'), named = side < 520 ? ends : points.species
  const labels = placeLabels([...named.map(p => ({ key: p.label, x: x(p.x) - m.l, y: y(p.y) - m.t, r: 5, text: p.label, bold: p.kind === 'Lignin peak', optional: side < 520 })),
    // the dots without a name still keep names off themselves
    ...points.species.filter(p => !named.includes(p)).map(p => ({ key: 'dot ' + p.label, x: x(p.x) - m.l, y: y(p.y) - m.t, r: 5, text: '', bold: false })),
    ...(soot === '1' ? points.hours.filter(p => p.h % 6 === 0).map(p => ({ key: 'h' + p.h, x: x(p.x) - m.l, y: y(p.y) - m.t, r: 3, text: String(p.h).padStart(2, '0') + ':00', bold: false, optional: true })) : [])], plotted.w, plotted.h)
  // only what follows the factor itself: ammonium falls with both, so it leans to neither
  const list = (s: typeof lean, k: 'x' | 'y') => s.filter(p => p[k] > .3).slice(0, 3).map(p => /^[A-Z][a-z]/.test(p.label) ? p.label[0].toLowerCase() + p.label.slice(1) : p.label).join(', ') || 'nothing clearly'
  const text = (p: { x: number; y: number; n: number }) => [xf + ' ' + fmt(p.x, 2), yf + ' ' + fmt(p.y, 2), p.n + ' filters']
  return <>
    <div className="frame-controls">
      <strong>{xf === yf ? 'Choose two different factors.' : 'Closer to ' + yf + ': ' + list(lean, 'y') + '. Closer to ' + xf + ': ' + list([...lean].reverse(), 'x') + '.'}</strong>
      <ChartGuide trigger="How to read this" heading="Two factors, one plane">
        <p>The position of a measurement is its rank correlation with each factor’s amount, over all Addis filters that have both. Top right follows both factors. The dashed line is where both are equal.</p>
        <p>A single value is uncertain by about 0.1, so read groups and clear distances, not small gaps.</p>
        <p>The thin loop is black carbon at each hour of the day. It shows which hours’ soot goes with which factor.</p>
        <p>“Within each month” compares filters of the same month only, so a shared season cannot make a link.</p>
        <p>Organic groups, EC and OC come from the same infrared spectra as the factors, so they had to agree to some degree. Ions, metals, dust elements and black carbon were measured in other ways.</p>
      </ChartGuide>
    </div>
    <div className="frame-controls">
      <Select label="Upwards" value={yf} options={patterns} onChange={setY} /><Select label="To the right" value={xf} options={patterns} onChange={setX} />
      <Segmented label="Compare" options={bases} value={basis} onChange={setBasis} /><Toggle label="Soot by hour" checked={soot === '1'} onChange={v => setSoot(v ? '1' : '0')} />
    </div>
    <div ref={box} className="chart-wrap centred">
      <svg width={side} height={side} fontFamily={FONT.family} fontSize={11.5} role="group" aria-label={'Measurements by rank correlation with ' + xf + ' and ' + yf}>
        {x.ticks(6).map(v => <g key={v}><line x1={x(v)} x2={x(v)} y1={m.t} y2={side - m.b} stroke={v === 0 ? INK.axis : INK.grid} /><line y1={y(v)} y2={y(v)} x1={m.l} x2={side - m.r} stroke={v === 0 ? INK.axis : INK.grid} />
          <text x={x(v)} y={side - m.b + 15} textAnchor="middle" fill={INK.muted}>{fmt(v, 1)}</text><text x={m.l - 6} y={y(v)} dy=".35em" textAnchor="end" fill={INK.muted}>{fmt(v, 1)}</text></g>)}
        <line x1={x(lo)} y1={y(lo)} x2={x(hi)} y2={y(hi)} stroke={INK.muted} strokeDasharray="5 4" />
        <text x={(m.l + side) / 2} y={side - 8} textAnchor="middle" fontWeight={600} fill={INK.text}>Correlation with {xf}</text>
        <text transform={`translate(14,${(side - m.b) / 2}) rotate(-90)`} textAnchor="middle" fontWeight={600} fill={INK.text}>Correlation with {yf}</text>
        {soot === '1' && <g><path d={line<typeof points.hours[number]>().x(p => x(p.x)).y(p => y(p.y)).curve(curveCatmullRomClosed)(points.hours)!} fill="none" stroke={INK.axis} strokeWidth={1.3} opacity={.7} />
          {points.hours.map(p => <circle key={p.h} cx={x(p.x)} cy={y(p.y)} r={p.h % 6 ? 2.4 : 3.6} fill={INK.axis} {...tip.bind(['Black carbon at ' + String(p.h).padStart(2, '0') + ':00', ...text(p)])} />)}</g>}
        {points.species.map(p => <circle key={p.field} cx={x(p.x)} cy={y(p.y)} r={p.kind === 'Lignin peak' ? 7 : 5} fill={colors[p.kind]} {...dotRim()} tabIndex={0} {...tip.bind([p.label, p.kind, ...text(p)])} />)}
        <g transform={`translate(${m.l},${m.t})`} pointerEvents="none">{labels.map(l => <g key={l.key}>{l.leader && <line x1={l.ax} y1={l.ay} x2={l.lx} y2={l.ly} stroke={INK.muted} />}
          <text x={l.tx} y={l.ty} dy=".35em" textAnchor={l.anchor} fontWeight={l.bold ? 700 : 400} fill={l.key.startsWith('h') ? INK.muted : INK.text} stroke={INK.panel} strokeWidth={3} paintOrder="stroke">{l.text}</text></g>)}</g>
      </svg>
      {tip.node}
    </div>
    <Key items={[...kinds.map(k => ({ label: k, color: colors[k] })), ...(soot === '1' ? [{ label: 'Black carbon by hour', color: INK.axis, kind: 'line' as const }] : [])]} />
    <DataTable rows={lean} rowKey={p => p.field} columns={[{ key: 'm', label: 'Measurement', value: p => p.label }, { key: 'k', label: 'Kind', value: p => p.kind }, { key: 'n', label: 'Filters', num: true, value: p => String(p.n) },
      { key: 'y', label: yf, num: true, value: p => fmt(p.y, 2) }, { key: 'x', label: xf, num: true, value: p => fmt(p.x, 2) }]} />
  </>
}
