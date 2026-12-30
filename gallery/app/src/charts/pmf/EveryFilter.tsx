import { useEffect, useId, useMemo, useRef, useState, type ReactNode } from 'react'
import { interpolateRgbBasis, line, rgb, scaleLinear, scaleSequential, scaleDiverging, quantileSorted, type ScaleLinear } from 'd3'
import { ChartFrame, Empty, Segmented } from '@/components/ChartFrame'
import { ChartGuide } from '@/components/ChartGuide'
import { ColorLegend } from '@/components/ColorLegend'
import { Select } from '@/components/Controls'
import { Key } from '@/components/Key'
import { useDimensions } from '@/hooks/useGalleryData'
import { useTooltip } from '@/hooks/useTooltip'
import { useAddisFilters, type AddisSpectra } from '@/lib/addisFilters'
import { useColourScheme } from '@/lib/colourSchemes'
import { clockHour, during, ends, meanDay, meanOf, ordered, orders, type AddisFilter, type Order } from '@/lib/everyFilter'
import { patterns } from '@/lib/fixedPmf'
import { fmt } from '@/lib/format'
import { useHighlight } from '@/lib/highlight'
import { pmfColor } from '@/lib/pmfPaper'
import { FONT, INK } from '@/lib/theme'
import { useSearchParam } from '@/lib/url'

const source = 'gallery/app/src/charts/pmf/EveryFilter.tsx'
const provenance = 'Public Addis FTIR scans, filter records and hourly aethalometer record, worked out in this browser with the recovered factors.'
const months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
const unitOf = (o: Order) => o === 'Lignin peak' ? '' : o === 'Potassium' || o === 'Black carbon' ? ' µg/m³' : ' %'
export const dayText = (date: string) => Number(date.slice(8, 10)) + ' ' + months[Number(date.slice(5, 7)) - 1] + ' ' + date.slice(0, 4)
export const shareText = (f: AddisFilter) => patterns.map((p, i) => ({ p, v: f.share[i] })).sort((a, b) => b.v - a.v).slice(0, 2).map(d => d.p + ' ' + fmt(100 * d.v, 0) + ' %').join(' · ')

const wallBands = [{ wn: 3400, label: 'O–H' }, { wn: 2920, label: 'C–H' }, { wn: 1710, label: 'C=O' }, { wn: 1610, label: 'C=C' }]
const views = ['Difference', 'Spectrum'] as const

/** All Addis spectra side by side, one column each, in an order the reader chooses. */
export function FilterWall() {
  const { data, message } = useAddisFilters()
  return <ChartFrame id="filterwall" title="Every Addis spectrum at once" source={source} provenance={provenance}
    subtitle="Each column is one filter: its infrared spectrum above, its five factors below. Put the filters in another order to see what changes with it">
    {data ? <Wall data={data} /> : <Empty>{message}</Empty>}
  </ChartFrame>
}

function Wall({ data }: { data: AddisSpectra }) {
  const [order, setOrder] = useSearchParam<Order>('every.order', 'Date', orders)
  const [view, setView] = useSearchParam<typeof views[number]>('every.view', 'Difference', views)
  const alike = (f: AddisFilter) => data.map.place(f.shape).x
  const list = useMemo(() => ordered(data.filters, order, alike), [data, order])
  const mean = useMemo(() => meanOf(data.filters.map(f => f.shape)), [data])
  // above 3700 and from 2300 to 1850 cm⁻¹ there are no bands, only noise
  const segments = useMemo(() => { const all = data.wn.map((_, i) => i).filter(i => data.wn[i] < 3720).reverse(); return [all.filter(i => i >= data.cut), all.filter(i => i < data.cut && data.wn[i] < 1850)] }, [data])
  const diverging = useColourScheme('filterwall', 'diverging'), sequential = useColourScheme('filterwall-spectrum', 'sequential')
  const difference = view === 'Difference'
  const value = (f: AddisFilter, i: number) => 100 * (difference ? f.shape[i] - mean[i] : f.shape[i])
  const limits = useMemo(() => {
    const all = data.filters.flatMap(f => segments.flat().map(i => value(f, i))).sort((a, b) => a - b)
    return difference ? Math.max(-quantileSorted(all, .02)!, quantileSorted(all, .98)!) : quantileSorted(all, .99)!
  }, [data, view])
  const stops = (difference ? diverging : sequential).stops
  const color = useMemo(() => difference ? scaleDiverging([-limits, 0, limits], interpolateRgbBasis(stops)).clamp(true) : scaleSequential([0, limits], interpolateRgbBasis(stops)).clamp(true), [limits, stops.join()])
  const groups = ends(list, order).map(g => ({ ...g, y: meanOf(g.filters.map(f => f.shape)) }))
  const change = segments.flat().map(i => ({ wn: data.wn[i], d: groups[1].y[i] - groups[0].y[i] })).sort((a, b) => a.d - b.d)
  const near = (c: { wn: number }) => Math.round(c.wn / 10) * 10 + ' cm⁻¹', up = change[change.length - 1], down = change[0]
  const top = Math.max(...groups.flatMap(g => segments.flat().map(i => g.y[i])))
  return <>
    <div className="frame-controls">
      <strong>{order === 'Date' ? 'The air changes with the season: more near ' + near(down) + ' in November to January, more near ' + near(up) + ' in July to September.'
        : (order === 'Similarity' ? 'From left to right on the map' : 'From low to high ' + order) + ', the spectra gain most near ' + near(up) + ' and lose most near ' + near(down) + '.'}</strong>
      <ChartGuide trigger="How to read this" heading="One column per filter">
        <p>Read a column from top to bottom as one filter’s spectrum, from 3700 to 1520 cm⁻¹. A horizontal stripe is a chemical band that many filters share.</p>
        <p>“Difference” shows where a filter has more or less than the average Addis filter. “Spectrum” shows the spectrum itself. Every spectrum is scaled to the same mean height, so colour shows its make-up and not how much was collected.</p>
        <p>Choose an order. If a band goes with the thing you ordered by, the stripe changes steadily from left to right. If not, it stays mixed. “Similarity” uses the horizontal direction of the map below.</p>
        <p>The factors were fitted to these same spectra, so a clean pattern under a factor shows what the model uses. Potassium and black carbon were measured separately.</p>
        <p>Columns are in date order but not spaced by date. Filters without the chosen measurement are left out. Otherwise all public Addis filters are shown, whatever Samples says. The part from 2500 to 1850 cm⁻¹ is left out because it holds no bands.</p>
      </ChartGuide>
    </div>
    <div className="frame-controls">
      <Select label="Order by" value={order} options={[...orders]} onChange={v => setOrder(v as Order)} />
      <Segmented label="Colour" options={views} value={view} onChange={setView} />
    </div>
    <Columns list={list} order={order} ids={data.ids} label="Addis spectra" segments={segments.map(rows => ({ rows, height: 0 }))} heights={[215, 125]} value={value} color={color}
      ticks={wallBands.map(b => ({ label: b.wn + ' ' + b.label, at: nearest(data.wn, b.wn) }))} factors
      tip={(f, row) => row === null ? [] : [Math.round(data.wn[row]) + ' cm⁻¹ · ' + (difference ? (value(f, row) > 0 ? '+' : '') + fmt(value(f, row), 0) + ' % of the mean height' : fmt(value(f, row), 0) + ' % of the mean height')]}
      side={{ title: 'Mean spectrum', groups: groups.map(g => ({ label: g.label, y: g.y })), max: top }} />
    <div className="legend"><ColorLegend scale={color as unknown as Ramp} scheme={(difference ? diverging : sequential).scheme} format={v => (difference && v > 0 ? '+' : '') + fmt(v, 0)} ticks={5} width={220}
      label={difference ? 'Difference from the average filter, % of the mean height' : 'Height, % of the mean height'} /></div>
    <Key items={[...patterns.map(p => ({ label: p, color: pmfColor(p), kind: 'square' as const })), ...groups.map((g, i) => ({ label: g.label + ', ' + g.filters.length + ' filters', color: sideColors()[i], kind: 'line' as const }))]} />
  </>
}
type Ramp = { domain(): number[]; (v: number): string }
const nearest = (wn: number[], at: number) => wn.reduce((best, w, i) => Math.abs(w - at) < Math.abs(wn[best] - at) ? i : best, 0)
const sideColors = () => [INK.accent, INK.warn]

/** Hourly soot under every filter: which hours fill up as a factor rises. */
export function SootDays() {
  const { data, message } = useAddisFilters()
  return <ChartFrame id="sootdays" title="When does the soot come?" source={source} provenance={provenance}
    subtitle="Each column is the 24 hours one filter sampled, 09:00 to 09:00, coloured by hourly black carbon">
    {data ? <Soot data={data} /> : <Empty>{message}</Empty>}
  </ChartFrame>
}

const evening = [18, 19, 20, 21, 22, 23], morning = [6, 7, 8]
function Soot({ data }: { data: AddisSpectra }) {
  const [order, setOrder] = useSearchParam<Order>('soot.order', 'Charcoal', orders)
  const list = useMemo(() => ordered(data.filters.filter(f => f.soot), order, f => data.map.place(f.shape).x), [data, order])
  const palette = useColourScheme('sootdays', 'sequential')
  const top = useMemo(() => quantileSorted(list.flatMap(d => d.f.soot!.filter((v): v is number => v !== null)).sort((a, b) => a - b), .98)!, [list])
  const color = useMemo(() => scaleSequential([0, top], interpolateRgbBasis(palette.stops)).clamp(true), [top, palette.stops.join()])
  const groups = ends(list, order).map(g => ({ ...g, y: meanDay(g.filters) }))
  const times = (hours: number[]) => fmt(during(groups[1].y, hours) / during(groups[0].y, hours), 1)
  return <>
    <div className="frame-controls">
      <strong>{order === 'Date' ? 'Soot has two peaks a day: around 07:00 and around 20:00.'
        : groups[1].label + ' against lowest, ordered by ' + order + ': evening soot is ' + times(evening) + ' times as high, morning soot ' + times(morning) + ' times.'}</strong>
      <ChartGuide trigger="How to read this" heading="The day under each filter">
        <p>A column runs from 09:00 at the top, through the evening and night, to 09:00 the next morning. Dark cells are hours with much black carbon. {list.length} filters have at least 20 measured hours.</p>
        <p>The band near the bottom is the morning peak. It is there on almost every day. The band in the middle is the evening peak.</p>
        <p>Order the days by Charcoal, then by Wood Burning. The evening band grows with Charcoal and hardly changes with Wood Burning. The lignin peak behaves like Charcoal.</p>
        <p>The factor orders use each factor’s share of the organic matter. Evening is 18:00 to midnight and morning is 06:00 to 09:00. Season and still air can raise soot and a factor together, so this does not prove a source.</p>
      </ChartGuide>
    </div>
    <div className="frame-controls"><Select label="Order by" value={order} options={[...orders]} onChange={v => setOrder(v as Order)} /></div>
    <Columns list={list} order={order} ids={data.ids} label="Hourly black carbon" segments={[{ rows: Array.from({ length: 24 }, (_, i) => i), height: 0 }]} heights={[250]} value={(f, i) => f.soot![i]} color={color}
      ticks={[0, 3, 6, 9, 12, 15, 18, 21].map(i => ({ label: String(clockHour(i)).padStart(2, '0') + ':00', at: i, edge: true }))} factors
      tip={(f, row) => row === null ? [] : [String(clockHour(row)).padStart(2, '0') + ':00 · ' + (f.soot![row] === null ? 'not measured' : fmt(f.soot![row]!, 1) + ' µg/m³ black carbon')]}
      side={{ title: 'Mean day, µg/m³', groups: groups.map(g => ({ label: g.label, y: g.y })), max: Math.max(...groups.flatMap(g => g.y)), format: v => fmt(v, 0) }} />
    <div className="legend"><ColorLegend scale={color as unknown as Ramp} scheme={palette.scheme} label="Black carbon, µg/m³" format={v => fmt(v, 0)} width={220} /></div>
    <Key items={[...patterns.map(p => ({ label: p, color: pmfColor(p), kind: 'square' as const })), ...groups.map((g, i) => ({ label: g.label + ', ' + g.filters.length + ' filters', color: sideColors()[i], kind: 'line' as const }))]} />
  </>
}

interface ColumnsProps {
  list: { f: AddisFilter; v: number }[]; order: Order; ids: Set<string>; label: string
  /** blocks of rows from top to bottom, with their heights in px */
  segments: { rows: number[]; height: number }[]; heights: number[]
  value: (f: AddisFilter, row: number) => number | null; color: (v: number) => string
  ticks: { label: string; at: number; edge?: boolean }[]
  factors: boolean
  tip: (f: AddisFilter, row: number | null) => string[]
  /** curves beside the picture, on the same rows */
  side: { title: string; groups: { label: string; y: ArrayLike<number> }[]; max: number; format?: (v: number) => string }
}
/** A picture with one column per filter, its factors under it, the ordering value under those, and two mean curves beside it. */
function Columns({ list, order, ids, label, segments, heights, value, color, ticks, tip: lines, side }: ColumnsProps) {
  const box = useRef<HTMLDivElement>(null), { width } = useDimensions(box), tip = useTooltip(box)
  const { focusId, setHover, openSample, selected } = useHighlight(ids), clip = useId()
  const small = width < 620, left = small ? 52 : 76, sideWidth = width > 780 ? 190 : 0, plot = Math.max(120, width - left - (sideWidth ? sideWidth + 18 : 6)), n = list.length, w = plot / n, gap = 6
  const tops = heights.map((_, i) => 20 + heights.slice(0, i).reduce((a, b) => a + b + gap, 0)), bottom = tops[tops.length - 1] + heights[heights.length - 1]
  const barTop = bottom + 10, bar = 62, stripTop = barTop + bar + 12, strip = order === 'Date' ? 0 : 34, height = stripTop + strip + 22
  // one pixel per cell, stretched: a hover then redraws a line, not 60,000 cells
  const pictures = useMemo(() => segments.map(({ rows }) => {
    const canvas = document.createElement('canvas'); canvas.width = n; canvas.height = rows.length
    const ctx = canvas.getContext('2d')
    if (!ctx || !n) return ''
    const image = ctx.createImageData(n, rows.length)
    list.forEach(({ f }, j) => rows.forEach((row, i) => {
      const v = value(f, row)
      if (v === null) return
      const c = rgb(color(v))
      image.data.set([c.r, c.g, c.b, 255], 4 * (i * n + j))
    }))
    ctx.putImageData(image, 0, 0)
    return canvas.toDataURL()
  }), [list, color, segments.map(s => s.rows.length).join()])
  const bars = useMemo(() => patterns.map((_, k) => list.map(({ f }, j) => {
    const under = f.share.slice(0, k).reduce((a, b) => a + b, 0)
    return `M${left + j * w},${barTop + bar * (1 - under)} h${w + .3} v${-bar * f.share[k]} h${-w - .3} z`
  }).join('')), [list, w, left, barTop])
  const values = list.map(d => d.v), y = scaleLinear([Math.min(0, ...values), Math.max(...values)], [stripTop + strip, stripTop])
  const profile = useMemo(() => strip ? list.map((d, j) => `M${left + j * w},${y(0)} H${left + (j + 1) * w} V${y(d.v)} H${left + j * w} z`).join('') : '', [list, w, left, strip, stripTop])
  const at = focusId ? list.findIndex(d => d.f.id === focusId) : -1
  const place = (row: number, edge = false) => {
    for (const [s, { rows }] of segments.entries()) { const i = rows.indexOf(row); if (i >= 0) return tops[s] + heights[s] * (i + (edge ? 0 : .5)) / rows.length }
    return NaN
  }
  const about = (j: number, row: number | null) => { const { f, v } = list[j]
    return [dayText(f.date), ...lines(f, row), shareText(f), ...(order === 'Date' || order === 'Similarity' || patterns.includes(order) ? [] : [order + ' ' + fmt(v, 2) + unitOf(order)])] }
  const locate = (e: React.MouseEvent) => {
    const r = e.currentTarget.getBoundingClientRect(), px = (e.clientX - r.left) * plot / r.width, py = 20 + (e.clientY - r.top) * (height - 42) / r.height
    const s = tops.findIndex((t, i) => py >= t && py < t + heights[i])
    return { j: Math.max(0, Math.min(n - 1, Math.floor(px / w))), row: s < 0 ? null : segments[s].rows[Math.floor((py - tops[s]) / heights[s] * segments[s].rows.length)] ?? null }
  }
  const [stepped, setStepped] = useState(-1)
  useEffect(() => setStepped(-1), [list])
  const step = (e: React.KeyboardEvent) => {
    if (e.key === 'Enter' && stepped >= 0) return openSample(list[stepped].f.id)
    const by = e.key === 'ArrowRight' ? 1 : e.key === 'ArrowLeft' ? -1 : 0
    if (!by) return
    e.preventDefault()
    const j = Math.max(0, Math.min(n - 1, stepped + by)), r = e.currentTarget.getBoundingClientRect()
    setStepped(j); setHover(list[j].f.id); tip.showAt(r.left + (j + .5) / n * r.width, r.top + 40, about(j, null))
  }
  // only a selection that holds some of these filters dims the rest
  const some = selected && list.some(d => selected.has(d.f.id)) ? selected : null
  const sx = scaleLinear([0, side.max * 1.04], [width - sideWidth + 6, width - 4]) as ScaleLinear<number, number>, colors = sideColors()
  const names: ReactNode[] = []
  if (order === 'Date') {
    let last = -99
    list.forEach(({ f }, j) => { const first = !j || list[j - 1].f.date.slice(0, 7) !== f.date.slice(0, 7), x = left + j * w
      if (first && (f.month % 3 === 1 || !j) && x - last > (small ? 44 : 58) && x < left + plot - 40) { last = x; names.push(<g key={j}><line x1={x} x2={x} y1={bottom} y2={barTop + bar + 5} stroke={INK.panel} /><text x={x} y={barTop + bar + 16} fill={INK.muted} fontSize={10.5}>{months[f.month - 1] + ' ' + f.date.slice(small ? 2 : 0, 4)}</text></g>) } })
  }
  return <div ref={box} className="chart-wrap">
    <svg width={width} height={height} fontFamily={FONT.family} fontSize={11.5} role="group" aria-label={label + ' of ' + n + ' filters, ordered by ' + order}>
      <defs><clipPath id={clip}><rect x={left} y={0} width={plot} height={height} /></clipPath></defs>
      {pictures.map((href, s) => <g key={s}><rect x={left} y={tops[s]} width={plot} height={heights[s]} fill={INK.empty} /><image href={href} x={left} y={tops[s]} width={plot} height={heights[s]} preserveAspectRatio="none" style={{ imageRendering: 'pixelated' }} /></g>)}
      {ticks.map(t => { const ty = place(t.at, t.edge); return <g key={t.label}><line x1={left - 4} x2={left} y1={ty} y2={ty} stroke={INK.axis} /><text x={left - 7} y={ty} dy=".35em" textAnchor="end" fill={INK.axis} fontSize={small ? 9.5 : 11}>{small ? t.label.split(' ')[0] : t.label}</text></g> })}
      {bars.map((d, k) => <path key={k} d={d} fill={pmfColor(patterns[k])} clipPath={`url(#${clip})`} />)}
      <text x={left - 7} y={barTop + bar / 2} dy=".35em" textAnchor="end" fill={INK.text} fontWeight={600} fontSize={small ? 9.5 : 11.5}>Factors</text>
      {names}
      {!!strip && <>
        <path d={profile} fill={patterns.includes(order) ? pmfColor(order) : INK.axis} />
        <text x={left - 7} y={stripTop + strip / 2} dy=".35em" textAnchor="end" fill={INK.text} fontWeight={600} fontSize={small ? 9.5 : 11.5}>{small ? 'Order' : order.split(' ')[0]}</text>
        <text x={left} y={height - 6} fill={INK.muted} fontSize={10.5}>{order === 'Similarity' ? 'Left on the map' : 'Lowest · ' + fmt(values[0], patterns.includes(order) ? 0 : 1) + unitOf(order)}</text>
        <text x={left + plot} y={height - 6} textAnchor="end" fill={INK.muted} fontSize={10.5}>{order === 'Similarity' ? 'Right on the map' : 'Highest · ' + fmt(values[n - 1], patterns.includes(order) ? 0 : 1) + unitOf(order)}</text>
      </>}
      {some && list.map((d, j) => !some.has(d.f.id) && <rect key={j} x={left + j * w} y={20} width={w + .3} height={barTop + bar - 20} fill={INK.panel} opacity={.8} />)}
      {at >= 0 && <rect x={left + at * w - 1} y={18} width={Math.max(w, 3) + 2} height={stripTop + strip - 18} fill="none" stroke={INK.text} strokeWidth={1.6} pointerEvents="none" />}
      <rect x={left} y={20} width={plot} height={height - 42} fill="transparent" style={{ cursor: 'pointer' }} tabIndex={0} role="application" aria-label={'Step through the filters with the left and right arrow keys. ' + label}
        onMouseMove={e => { const { j, row } = locate(e); setHover(list[j].f.id); tip.show(e, about(j, row)) }} onMouseLeave={() => { setHover(null); tip.hide() }}
        onClick={e => openSample(list[locate(e).j].f.id)} onKeyDown={step} onBlur={() => { setHover(null); tip.hide() }} />
      {!!sideWidth && <g>
        <text x={sx.range()[0]} y={12} fill={INK.text} fontWeight={600}>{side.title}</text>
        {segments.map(({ rows }, s) => <g key={s}>
          <rect x={sx.range()[0]} y={tops[s]} width={sx.range()[1] - sx.range()[0]} height={heights[s]} fill={INK.empty} opacity={.5} />
          {side.groups.map((g, k) => <path key={k} d={line<number>().x(r => sx(Math.max(0, g.y[r]))).y(r => place(r))(rows)!} fill="none" stroke={colors[k]} strokeWidth={2} />)}
          {at >= 0 && side.format && <path d={line<number>().defined(r => value(list[at].f, r) !== null).x(r => Math.min(width, sx(value(list[at].f, r)!))).y(r => place(r))(rows)!} fill="none" stroke={INK.text} strokeWidth={1.2} />}
        </g>)}
        {side.format && sx.ticks(3).map(v => <text key={v} x={sx(v)} y={bottom + 14} textAnchor="middle" fill={INK.muted} fontSize={10.5}>{v ? side.format!(v) : 0}</text>)}
      </g>}
    </svg>
    {tip.node}
  </div>
}
