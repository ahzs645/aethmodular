import { useRef } from 'react'
import { arc, area, max, scaleLinear, scaleTime, timeDay, timeFormat } from 'd3'
import { ChartFrame, Empty } from '@/components/ChartFrame'
import { ChartGuide } from '@/components/ChartGuide'
import { DataTable } from '@/components/DataTable'
import { Key } from '@/components/Key'
import { RosePanel, roseRadius } from '@/charts/weather/roseParts'
import { useDimensions } from '@/hooks/useGalleryData'
import { useTooltip } from '@/hooks/useTooltip'
import { useLoaded } from '@/lib/data'
import { fmt } from '@/lib/format'
import { pmfColor } from '@/lib/pmfPaper'
import { loadSmokeStory, stackDots, type Ranged, type SmokeStory } from '@/lib/smokeStory'
import { FONT, INK } from '@/lib/theme'

const source = 'gallery/app/src/charts/pmf/SmokeAddis.tsx'
const text = (r: Ranged) => fmt(r.mid, 2) + ' (' + fmt(r.lo, 2) + ' to ' + fmt(r.hi, 2) + ')'
const useStory = () => useLoaded('smokestory', loadSmokeStory)
const median = (v: number[]) => (v[Math.floor((v.length - 1) / 2)] + v[Math.ceil((v.length - 1) / 2)]) / 2

/** The Meskel bonfires as black carbon saw them, and that one filter among all Addis filters. */
export function SmokeNight() {
  const { data, error } = useStory()
  return <ChartFrame id="smokenight" title="One night of bonfires" source={source}
    subtitle="Meskel eve in Addis Ababa, 27 September 2023: hourly black carbon, and that day’s filter among all the others"
    provenance="gallery/data/export_smoke_story.py. Public hourly aethalometer record, FTIR scans, XRF potassium and the published 2023 factors.">
    {data ? <Night night={data.night} /> : <Empty>{error || 'Loading…'}</Empty>}
  </ChartFrame>
}

function Night({ night }: { night: SmokeStory['night'] }) {
  const box = useRef<HTMLDivElement>(null), { width } = useDimensions(box), tip = useTooltip(box), small = width < 620
  const left = small ? 78 : 118, right = width - 14, start = new Date(night.start), end = new Date(+start + 864e5)
  const hours = night.bc.map((v, i) => ({ t: new Date(+new Date(night.first) + i * 36e5), v }))
  const x = scaleTime([hours[0].t, hours[hours.length - 1].t], [left, right]), y = scaleLinear([0, max(hours, h => h.v ?? 0)! * 1.35], [190, 34])
  const nights = timeDay.range(timeDay.offset(hours[0].t, -1), hours[hours.length - 1].t).map(d => [+d + 18 * 36e5, +d + 30 * 36e5].map(v => Math.max(left, Math.min(right, x(new Date(v))))))
  const strips = [{ key: 'lignin', label: 'Lignin peak', ...night.lignin }, { key: 'potassium', label: 'Potassium', ...night.potassium }].map(s => ({ ...s, mid: median(s.all) }))
  const most = Math.max(...strips.map(s => s.value / s.mid)), m = scaleLinear([-1, Math.ceil(most)], [left, right - 10]), dot = small ? 3 : 4.4
  const parts = Object.entries(night.published).filter(([, v]) => v > 0).sort((a, b) => b[1] - a[1])
  const stripTop = 232, stripHeight = 92, barTop = stripTop + 2 * stripHeight + 52
  let run = 0
  return <>
    <div className="frame-controls">
      <strong>The bonfire filter has {fmt(night.lignin.value / strips[0].mid, 0)} times the usual lignin and {fmt(night.potassium.value / strips[1].mid, 0)} times the usual potassium, both the highest on record.</strong>
      <ChartGuide trigger="Why this night" heading="A known wood fire">
        <p>On Meskel eve, bonfires called Demera are lit across the city. One SPARTAN filter ran from 09:00 that day to 09:00 the next. It is the only public Addis filter from such a night.</p>
        <p>Each small dot below is another Addis filter, placed by how many times the median it holds. The lignin peak is the narrow band near 1515 cm⁻¹ per volume of air.</p>
        <p>Black carbon alone would not pick this night out. Its evening peak ranks {night.evening.rank} of {night.evening.n}. The kind of smoke was unusual, not the amount of soot.</p>
        <p>The published PMF result gives this filter mostly to Charcoal. One night cannot prove what the factor is.</p>
      </ChartGuide>
    </div>
    <div ref={box} className="chart-wrap">
      <svg width={width} height={barTop + 58} fontFamily={FONT.family} fontSize={11.5} role="group" aria-label="Meskel eve in black carbon, lignin, potassium and the published factors">
        <rect x={left} y={34} width={right - left} height={156} fill={INK.empty} />
        {nights.map(([a, b], i) => b > a && <rect key={i} x={a} y={34} width={b - a} height={156} fill={INK.neutral} opacity={.45} />)}
        <rect x={x(start)} y={24} width={x(end) - x(start)} height={166} fill={INK.warn} opacity={.14} />
        <text x={(x(start) + x(end)) / 2} y={16} textAnchor="middle" fontWeight={600} fill={INK.warn}>{small ? 'The filter' : 'The filter ran here'}</text>
        <path d={area<typeof hours[number]>().defined(h => h.v !== null).x(h => x(h.t)).y0(190).y1(h => y(h.v!))(hours)!} fill={INK.axis} opacity={.75} />
        {[0, 10, 20, 30].filter(v => v < y.domain()[1]).map(v => <text key={v} x={left - 6} y={y(v)} dy=".35em" textAnchor="end" fill={INK.muted}>{v}</text>)}
        <text x={0} y={104} fill={INK.text} fontWeight={600}>{small ? 'BC' : 'Black carbon'}</text><text x={0} y={119} fill={INK.muted} fontSize={10}>µg/m³</text>
        {x.ticks(timeDay).filter(d => x(d) < right - 20).map(d => <text key={+d} x={x(d) + 3} y={204} fill={INK.muted} fontSize={10}>{timeFormat(small ? '%-d' : '%-d Sep')(new Date(+d))}</text>)}
        {hours.filter(h => h.v !== null).map(h => <rect key={+h.t} x={x(h.t)} y={34} width={(right - left) / hours.length} height={156} fill="transparent" {...tip.bind([timeFormat('%-d %B, %H:00')(h.t), 'Black carbon · ' + fmt(h.v!, 1) + ' µg/m³'])} />)}
        {strips.map((s, i) => {
          const base = stripTop + (i + 1) * stripHeight - 18, others = s.all.slice(); others.splice(others.indexOf(s.value), 1)
          const placed = stackDots(others.map(v => m(Math.max(-1, v / s.mid))), dot), tall = Math.max(...placed.map(p => p.row)) + 1, up = Math.min(dot, (stripHeight - 30) / tall)
          return <g key={s.key}>
            <line x1={left} x2={right} y1={base + 3} y2={base + 3} stroke={INK.grid} />
            <text x={0} y={base - 14} fill={INK.text} fontWeight={600}>{s.label}</text><text x={0} y={base} fill={INK.muted} fontSize={10}>{s.all.length} filters</text>
            {placed.map((p, j) => <circle key={j} cx={p.x} cy={base - p.row * up} r={dot / 2} fill={INK.muted} opacity={.75} />)}
            <g tabIndex={0} {...tip.bind(['The bonfire filter', s.label + ' · ' + fmt(s.value / s.mid, 1) + ' times the median', 'Rank 1 of ' + s.all.length])}>
              <circle cx={m(s.value / s.mid)} cy={base - 4} r={8} fill={INK.warn} />
              <text x={m(s.value / s.mid) - (i ? -13 : 13)} y={base - 1} textAnchor={i ? 'start' : 'end'} fontWeight={600} fill={INK.warn}>{fmt(s.value / s.mid, 1)}×{small ? '' : ' the median'}</text>
            </g>
          </g>
        })}
        {m.ticks(small ? 5 : 10).filter(v => v >= 0).map(v => <text key={v} x={m(v)} y={stripTop + 2 * stripHeight + 2} textAnchor="middle" fill={INK.muted}>{v}×</text>)}
        <text x={0} y={barTop + 14} fill={INK.text} fontWeight={600}>Published</text><text x={0} y={barTop + 28} fill={INK.muted} fontSize={10}>factors, %</text>
        {parts.map(([k, v]) => {
          const x0 = left + (right - left) * run / 100, w = (right - left) * v / 100
          run += v
          return <g key={k} {...tip.bind([k, v + ' % of the fitted organic matter'])}>
            <rect x={x0} y={barTop} width={Math.max(1, w - 2)} height={28} rx={3} fill={pmfColor(k)} />
            {w > 34 && <text x={x0 + 1} y={barTop + 44} fill={INK.text}>{(w > 150 ? k + ' ' : w > 95 ? k.split(' ')[0] + ' ' : '') + v}</text>}
          </g>
        })}
      </svg>
      {tip.node}
    </div>
    <Key items={[{ label: 'The bonfire filter', color: INK.warn }, { label: 'Other Addis filters', color: INK.muted }, ...parts.map(([k]) => ({ label: k, color: pmfColor(k), kind: 'square' as const }))]} />
    <p className="chart-note">Shaded: 18:00 to 06:00. The median is 1×.</p>
  </>
}

const row = { display: 'flex', flexWrap: 'wrap', gap: 10, justifyContent: 'center' } as const

/** Where the wind blows from when each factor is above its usual level. */
export function SmokeRose() {
  const { data, error } = useStory()
  return <ChartFrame id="smokerose" title="Which wind brings it?" source={source}
    subtitle="Factor amounts at Addis Ababa by the direction the wind came from, against the same month’s mean"
    provenance="gallery/data/export_smoke_story.py. Hourly wind from Bole airport where recorded, otherwise ERA5; five-factor amounts from the public scans.">
    {data ? <Rose rose={data.rose} /> : <Empty>{error || 'Loading…'}</Empty>}
  </ChartFrame>
}

function Rose({ rose }: { rose: SmokeStory['rose'] }) {
  const box = useRef<HTMLDivElement>(null), { width } = useDimensions(box), tip = useTooltip(box)
  const roses = [{ key: 'wood', label: 'Wood Burning', v: rose.wood }, { key: 'charcoal', label: 'Charcoal', v: rose.charcoal }]
  const size = Math.round(Math.max(240, Math.min(360, (width - 10) / 2))), R = roseRadius(size), r = scaleLinear([.6, 1.4], [0, R]).clamp(true), n = rose.sectors.length, half = Math.PI / n
  const wedge = arc<{ a: number; v: number }>().startAngle(d => d.a - half + .03).endAngle(d => d.a + half - .03).innerRadius(d => r(Math.min(1, d.v))).outerRadius(d => r(Math.max(1, d.v)))
  const signed = (v: number) => (v < 1 ? '−' : '+') + Math.abs(Math.round(100 * (v - 1))) + ' %'
  return <>
    <div className="frame-controls">
      <strong>Wood Burning is higher when the wind comes from the south and west, and lower from the east. Charcoal hardly changes.</strong>
      <ChartGuide trigger="How to read the roses" heading="Wind and the two factors">
        <p>The bold ring is the usual level for the month. A solid wedge outside it means more than usual when the wind blows from there. A pale wedge inside it means less.</p>
        <p>The site is near Bole, and most of the city lies to its west. So smoke from the city, or from beyond it, may raise Wood Burning. The rose cannot say how far away the source is.</p>
        <p>Charcoal does not depend on direction, which fits sources all around the site.</p>
        <p>Every hour counts with the value of its 24-hour filter. That blurs directions, so the real contrast is probably larger. The thin lines are 5 to 95 % ranges over resampled months.</p>
      </ChartGuide>
    </div>
    <div ref={box} className="chart-wrap">
      <div style={row}>{roses.map(d => <RosePanel key={d.key} size={size} title={d.label} titleColor={INK.text} nSectors={n} foot={rose.n + ' filters'}
        rings={[.8, 1, 1.2].map(v => ({ r: r(v), label: v === 1 ? 'usual' : signed(v) }))}>
        {d.v.map((v, i) => {
          const a = 2 * half * i, [x1, y1, x2, y2] = [v.lo, v.hi].flatMap(k => [Math.sin(a) * r(k), -Math.cos(a) * r(k)])
          return <g key={i} {...tip.bind([d.label + ' · wind from ' + rose.sectors[i], signed(v.mid) + ' against the month’s mean', 'Range ' + signed(v.lo) + ' to ' + signed(v.hi), rose.hours[i].toLocaleString('en-US') + ' hours of wind'])}>
            <path d={arc()({ startAngle: a - half, endAngle: a + half, innerRadius: 0, outerRadius: R })!} fill="transparent" />
            <path d={wedge({ a, v: v.mid })!} fill={pmfColor(d.label)} opacity={v.mid < 1 ? .35 : .9} />
            <line x1={x1} y1={y1} x2={x2} y2={y2} stroke={INK.text} strokeWidth={1.2} />
          </g>
        })}
        <circle r={r(1)} fill="none" stroke={INK.text} strokeWidth={1.6} />
      </RosePanel>)}</div>
      {tip.node}
    </div>
    <DataTable rows={rose.sectors.map((_, i) => i)} rowKey={String} columns={[{ key: 'd', label: 'Wind from', value: i => rose.sectors[i] }, { key: 'h', label: 'Hours', num: true, value: i => rose.hours[i].toLocaleString('en-US') },
      ...roses.map(d => ({ key: d.key, label: d.label + ', times the month’s mean', num: true, value: (i: number) => text(d.v[i]) }))]} />
  </>
}
