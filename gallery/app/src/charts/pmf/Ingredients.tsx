import { useMemo, useRef, useState } from 'react'
import { area, curveMonotoneX, line, scaleLinear } from 'd3'
import { ChartFrame, Empty } from '@/components/ChartFrame'
import { ChartGuide } from '@/components/ChartGuide'
import { Select, Toggle } from '@/components/Controls'
import { Key } from '@/components/Key'
import { useDimensions } from '@/hooks/useGalleryData'
import { useTooltip } from '@/hooks/useTooltip'
import { useAddisFilters, type AddisSpectra } from '@/lib/addisFilters'
import { patterns } from '@/lib/fixedPmf'
import { fmt } from '@/lib/format'
import { useHighlight } from '@/lib/highlight'
import { ingredients, takeApart, type Made } from '@/lib/spectrumIngredients'
import { FONT, INK } from '@/lib/theme'
import { useSearchParam } from '@/lib/url'
import { dayText } from './EveryFilter'

const average = 'Average filter', orders = ['Date', ...ingredients.map(d => d.label)]
const shown = [average, ...patterns]
const bands = [{ wn: 3695, label: 'Clay' }, { wn: 3200, label: 'N–H' }, { wn: 2920, label: 'C–H' }, { wn: 1710, label: 'C=O' }, { wn: 1620, label: 'Water, C=C' }]

/** A spectrum split into the infrared signal of five measured ingredients, for every Addis filter and every factor. */
export function Ingredients() {
  const { data, message } = useAddisFilters()
  return <ChartFrame id="ingredients" title="What is a spectrum made of?" source="gallery/app/src/charts/pmf/Ingredients.tsx"
    provenance="Public Addis FTIR scans and filter chemistry, worked out in this browser. Held-out score: research/ftir_hips_chem/spectral_methods_20261228.ipynb."
    subtitle="Each colour is the part of the infrared signal that one measured ingredient explains. Take ingredients away to see what is left">
    {data ? <Parts data={data} /> : <Empty>{message}</Empty>}
  </ChartFrame>
}

function Parts({ data }: { data: AddisSpectra }) {
  const made = useMemo(() => takeApart(data), [data])
  const [what, setWhat] = useSearchParam<string>('made.show', average, shown), [order, setOrder] = useSearchParam<string>('made.order', 'Date', orders)
  const [gone, setGone] = useState<ReadonlySet<number>>(new Set())
  const box = useRef<HTMLDivElement>(null), { width } = useDimensions(box), tip = useTooltip(box)
  const ids = useMemo(() => new Set(made.filters.map(d => d.f.id)), [made]), { focusId, setHover, openSample } = useHighlight(ids)
  const kept = ingredients.map((_, k) => k).filter(k => !gone.has(k)), factor = (patterns as readonly string[]).indexOf(what)
  const focus = made.filters.find(d => d.f.id === focusId)
  // a hovered or pinned filter takes over the picture; otherwise the chosen average or factor
  const view = useMemo(() => {
    const mean = made.shapes.map(s => s.reduce((a, b) => a + b, 0) / s.length)
    if (!focus && factor >= 0) return { title: what, load: made.factors[factor].map((v, k) => v / mean[k]), y: data.factors[factor] }
    const list = focus ? [focus] : made.filters, load = ingredients.map((_, k) => list.reduce((s, d) => s + d.load[k], 0) / list.length)
    const y = data.wn.map((_, i) => list.reduce((s, d) => s + d.f.shape[i] * d.f.height, 0) / list.length)
    return { title: focus ? dayText(focus.f.date) : average, load, y: Float64Array.from(y) }
  }, [made, data, focus, factor, what])
  const small = width < 620, left = small ? 8 : 12, right = width - 8, high = small ? 220 : 270, top = 38
  const all = useMemo(() => data.wn.map((_, i) => i).filter(i => data.wn[i] < 3760).reverse(), [data]), parts = [all.filter(i => i >= data.cut), all.filter(i => i < data.cut && data.wn[i] < 1850)]
  const span = (p: number[]) => data.wn[p[0]] - data.wn[p[p.length - 1]], split = left + (right - left - 14) * span(parts[0]) / (span(parts[0]) + span(parts[1]))
  const xs = [scaleLinear([data.wn[parts[0][0]], data.wn[parts[0][parts[0].length - 1]]], [left, split]), scaleLinear([data.wn[parts[1][0]], data.wn[parts[1][parts[1].length - 1]]], [split + 14, right])]
  const piece = (k: number, i: number) => view.load[k] * made.shapes[k][i], removed = (i: number) => [...gone].reduce((s, k) => s + piece(k, i), 0)
  const left_ = (i: number) => view.y[i] - removed(i)
  const y = scaleLinear([Math.min(0, ...all.map(left_)), Math.max(...all.map(i => Math.max(view.y[i], ingredients.reduce((s, _, k) => s + piece(k, i), 0)))) * 1.06], [top + high, top])
  const stack = (k: number) => area<number>().x(i => xs[data.wn[i] > 2000 ? 0 : 1](data.wn[i])).curve(curveMonotoneX)
    .y0(i => y(kept.filter(j => j < k).reduce((s, j) => s + piece(j, i), 0))).y1(i => y(kept.filter(j => j <= k).reduce((s, j) => s + piece(j, i), 0)))
  const sorted = useMemo(() => {
    const k = orders.indexOf(order) - 1, share = (d: Made['filters'][number]) => d.part[k] / d.part.reduce((a, b) => a + b, 0)
    return k < 0 ? made.filters : [...made.filters].sort((a, b) => share(a) - share(b))
  }, [made, order])
  const ribbonTop = top + high + 58, ribbon = 120, w = (right - left) / sorted.length
  const columns = useMemo(() => kept.map((k, n) => sorted.map((d, j) => {
    const all = d.part.reduce((a, b) => a + b, 0), under = kept.slice(0, n).reduce((s, q) => s + d.part[q], 0) / all
    return `M${left + j * w},${ribbonTop + ribbon * (1 - under)} h${w + .3} v${-ribbon * d.part[k] / all} h${-w - .3} z`
  }).join('')), [sorted, w, left, ribbonTop, kept.join()]) // eslint-disable-line react-hooks/exhaustive-deps
  const barTop = ribbonTop + ribbon + 46, row = 25, name = small ? 104 : 168, barWidth = right - name, height = barTop + patterns.length * row + 4
  const at = focus ? sorted.indexOf(focus) : -1, fossil = made.factors[patterns.indexOf('Fossil Fuel Combustion')], salt = made.factors[patterns.indexOf('Sea Salt Mixed')]
  // the first filter of a quarter gets its month, where the one before leaves room
  const months: { x: number; text: string }[] = []
  if (order === 'Date') sorted.forEach((d, j) => {
    const x = left + j * w, before = months[months.length - 1]
    if (d.f.month % 3 === 1 && (!j || sorted[j - 1].f.date.slice(0, 7) !== d.f.date.slice(0, 7)) && x < right - 50 && (!before || x - before.x > (small ? 72 : 62))) months.push({ x, text: dayText(d.f.date).slice(-8) })
  })
  const percent = (part: number[], k: number) => fmt(100 * part[k] / part.reduce((a, b) => a + b, 0), 0) + ' %'
  return <>
    <div className="frame-controls">
      <strong>The Fossil Fuel Combustion factor is {fmt(100 * fossil[0], 0)} % ammonium sulfate, and Sea Salt Mixed is {fmt(100 * salt[1], 0)} % dust. Charcoal is a mixture of everything.</strong>
      <ChartGuide trigger="How to read this" heading="Taking a spectrum apart">
        <p>We know from other measurements how much sulfate, dust, potassium and black carbon is on each filter. One calculation asks: which five shapes, added up in those amounts, give all {made.filters.length} spectra best?</p>
        <p>The calculation gets no spectrum of any pure substance. It still finds the double hump of ammonium near 3200 cm⁻¹, the small clay peaks near 3620 and 3695, and the C–H and C=O peaks of organic matter.</p>
        <p>On months it had not seen, the sum explains about 70 % of the differences between filters. Total mass alone explains none.</p>
        <p>The black line is the measured spectrum. When you take an ingredient away, the line drops by that part. The bars below show the same split for every filter and for the five PMF factors.</p>
        <p>Sulfate, dust and the other mass do most of the work. The potassium and black carbon parts improve the fit only slightly. They are not the infrared signal of potassium or soot, but of whatever comes with them. Still, the factors use them differently in every one of 80 repeats: Wood Burning needs the potassium part, and Charcoal the black carbon part.</p>
        <p>The shares are shares of the infrared signal above 1520 cm⁻¹, not of mass. Filters without all the measurements are left out.</p>
      </ChartGuide>
    </div>
    <div className="frame-controls">
      <Select label="Show" value={what} options={shown} onChange={setWhat} />
      <Select label="Order filters by" value={order} options={orders} onChange={setOrder} />
    </div>
    <div className="frame-controls" role="group" aria-label="Ingredients to keep">
      {ingredients.map((d, k) => <Toggle key={d.key} label={d.label} title={d.about} checked={!gone.has(k)} onChange={on => setGone(old => { const next = new Set(old); if (on) next.delete(k); else next.add(k); return next })} />)}
    </div>
    <div ref={box} className="chart-wrap">
      <svg width={width} height={height} fontFamily={FONT.family} fontSize={11.5} role="group" aria-label={'Spectrum of ' + view.title + ' split into five ingredients'}>
        <text x={left} y={13} fill={INK.text} fontWeight={600} fontSize={13}>{view.title}{focus ? ' · ' + focus.f.id : ''}</text>
        {bands.map(b => { const x = xs[b.wn > 2000 ? 0 : 1](b.wn); return <g key={b.wn}><line x1={x} x2={x} y1={top} y2={top + high} stroke={INK.grid} /><text x={Math.min(x, right - 2)} y={top - 3} textAnchor={x > right - 40 ? 'end' : 'middle'} fill={INK.muted} fontSize={10.5}>{small && b.label.includes(',') ? '' : b.label}</text></g> })}
        {kept.map(k => parts.map((p, s) => <path key={k + ' ' + s} d={stack(k)(p)!} fill={ingredients[k].color} fillOpacity={.82} {...tip.bind([ingredients[k].label, ingredients[k].about, percent(ingredients.map((_, j) => view.load[j] * made.shapes[j].reduce((a, b) => a + b, 0)), k) + ' of the signal'])} />))}
        {parts.map((p, s) => <g key={s} pointerEvents="none">
          <line x1={xs[s].range()[0]} x2={xs[s].range()[1]} y1={y(0)} y2={y(0)} stroke={INK.axis} />
          <path d={line<number>().x(i => xs[s](data.wn[i])).y(i => y(left_(i)))(p)!} fill="none" stroke={INK.text} strokeWidth={1.8} />
          {xs[s].ticks(s ? 3 : small ? 4 : 7).map(v => <text key={v} x={xs[s](v)} y={top + high + 16} textAnchor="middle" fill={INK.muted}>{v}</text>)}
        </g>)}
        <text x={(left + right) / 2} y={top + high + 31} textAnchor="middle" fill={INK.text} fontWeight={600}>Wavenumber (cm⁻¹)</text>
        <text x={left} y={ribbonTop - 8} fill={INK.text} fontWeight={600} fontSize={13}>Every filter, share of its signal</text>
        <rect x={left} y={ribbonTop} width={right - left} height={ribbon} fill={INK.empty} />
        {columns.map((d, n) => <path key={n} d={d} fill={ingredients[kept[n]].color} fillOpacity={.88} />)}
        {months.map(m => <text key={m.x} x={m.x} y={ribbonTop + ribbon + 14} fill={INK.muted} fontSize={10.5}>{m.text}</text>)}
        {order !== 'Date' && <><text x={left} y={ribbonTop + ribbon + 14} fill={INK.muted} fontSize={10.5}>Smallest share</text><text x={right} y={ribbonTop + ribbon + 14} textAnchor="end" fill={INK.muted} fontSize={10.5}>Largest share of {order.toLowerCase()}</text></>}
        {at >= 0 && <rect x={left + at * w - 1} y={ribbonTop - 2} width={Math.max(3, w) + 2} height={ribbon + 4} fill="none" stroke={INK.text} strokeWidth={1.6} pointerEvents="none" />}
        <rect x={left} y={ribbonTop} width={right - left} height={ribbon} fill="transparent" style={{ cursor: 'pointer' }}
          onMouseMove={e => { const r = e.currentTarget.getBoundingClientRect(), d = sorted[Math.max(0, Math.min(sorted.length - 1, Math.floor((e.clientX - r.left) / r.width * sorted.length)))]
            setHover(d.f.id); tip.show(e, [dayText(d.f.date), ...ingredients.map((q, k) => q.label + ' ' + percent(d.part, k))]) }}
          onMouseLeave={() => { setHover(null); tip.hide() }} onClick={e => { const r = e.currentTarget.getBoundingClientRect(); openSample(sorted[Math.max(0, Math.min(sorted.length - 1, Math.floor((e.clientX - r.left) / r.width * sorted.length)))].f.id) }} />
        <text x={left} y={barTop - 10} fill={INK.text} fontWeight={600} fontSize={13}>The five PMF factors</text>
        {patterns.map((p, i) => <g key={p} style={{ cursor: 'pointer' }} onClick={() => setWhat(p === what ? average : p)}>
          <text x={name - 8} y={barTop + i * row + 13} textAnchor="end" fill={INK.text} fontWeight={p === what ? 700 : 400}>{small ? p.split(' ')[0] : p}</text>
          {kept.map(k => { const before = kept.filter(j => j < k).reduce((s, j) => s + made.factors[i][j], 0), v = made.factors[i][k]
            return <g key={k}><rect x={name + before * barWidth} y={barTop + i * row} width={Math.max(0, v * barWidth - 1.5)} height={18} rx={2} fill={ingredients[k].color} fillOpacity={.88} {...tip.bind([p, ingredients[k].label + ' ' + fmt(100 * v, 0) + ' %'])} />
              {v * barWidth > 34 && <text x={name + (before + v / 2) * barWidth} y={barTop + i * row + 13} textAnchor="middle" fill={ingredients[k].key === 'Potassium' ? '#1c2733' : '#fff'} fontWeight={600} fontSize={11} pointerEvents="none">{fmt(100 * v, 0)} %</text>}</g> })}
        </g>)}
      </svg>
      {tip.node}
    </div>
    <Key items={[...kept.map(k => ({ label: ingredients[k].label, color: ingredients[k].color, kind: 'square' as const, hint: ingredients[k].about })), { label: gone.size ? 'Measured, less what you took away' : 'Measured spectrum', color: INK.text, kind: 'line' as const }]} />
  </>
}
