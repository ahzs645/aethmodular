import { useMemo, useRef } from 'react'
import { extent, median, scaleLinear } from 'd3'
import { ChartFrame, Empty, Segmented } from '@/components/ChartFrame'
import { ChartGuide } from '@/components/ChartGuide'
import { Key } from '@/components/Key'
import { useDimensions } from '@/hooks/useGalleryData'
import { useTooltip } from '@/hooks/useTooltip'
import { useLoaded } from '@/lib/data'
import { fmt } from '@/lib/format'
import { dotFill, dotRim, useHighlight } from '@/lib/highlight'
import { ranks } from '@/lib/stats'
import { FONT, INK } from '@/lib/theme'
import { useSearchParam } from '@/lib/url'
import { dayText } from './EveryFilter'

interface Site { code: string; name: string; id: string[]; date: string[]; height: number[]; calcium: (number | null)[]; agree: number }
interface Data { noise: number; sites: Site[] }
const load = () => import('@/lib/gypsum.json').then(m => m.default as unknown as Data)
const months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
const against = ['Time of year', 'Calcium'] as const
const short = (s: string) => s.split(',')[0]
const place = (date: string) => (Date.parse(date) - Date.parse(date.slice(0, 4) + '-01-01')) / 864e5
const rho = (a: number[], b: number[]) => { const p = ranks(a), q = ranks(b), m = (p.length + 1) / 2, s = (x: number[], y: number[]) => x.reduce((t, v, i) => t + (v - m) * (y[i] - m), 0); return s(p, q) / Math.sqrt(s(p, p) * s(q, q)) }

/** The narrow gypsum band on every SPARTAN filter, by site, then by season or calcium for one of them. */
export function Gypsum() {
  const { data, error } = useLoaded('gypsum', load)
  return <ChartFrame id="gypsum" title="Where is there gypsum in the air?" source="gallery/app/src/charts/pmf/Gypsum.tsx"
    provenance="Public SPARTAN FTIR scans and calcium: gallery/data/export_spectral_methods.py."
    subtitle="Each dot is one filter. Its height is the size of a narrow gypsum band at 3544 cm⁻¹. Choose a site to see when it comes">
    {data ? <Dots data={data} /> : <Empty>{error || 'Loading the bands…'}</Empty>}
  </ChartFrame>
}

function Dots({ data }: { data: Data }) {
  const sites = useMemo(() => data.sites.map(s => ({ ...s, middle: median(s.height)! })).sort((a, b) => b.middle - a.middle), [data])
  const [code, setCode] = useSearchParam<string>('gypsum.site', 'ETAD', sites.map(s => s.code)), [by, setBy] = useSearchParam<typeof against[number]>('gypsum.by', against[0], against)
  const site = sites.find(s => s.code === code) ?? sites[0], limit = 5 * data.noise
  const box = useRef<HTMLDivElement>(null), { width } = useDimensions(box), tip = useTooltip(box)
  const ids = useMemo(() => new Set(site.id), [site]), { focusId, setHover, openSample } = useHighlight(ids)
  const wide = width > 860, list = wide ? width * .52 : width, left = 104, row = 15.5, top = 22, rows = top + sites.length * row
  const x = scaleLinear([-3, 21], [left, list - 12]), side = wide ? Math.min(440, width - list - 26) : Math.min(440, width), pad = { l: 40, r: 10, t: 34, b: 40 }
  const strips = useMemo(() => sites.map((s, r) => s.height.map(v => `M${x(Math.max(-3, Math.min(21, v))).toFixed(1)},${(top + (r + .5) * row).toFixed(1)}h0`).join('')), [sites, list]) // eslint-disable-line react-hooks/exhaustive-deps
  const points = site.id.map((id, i) => ({ id, date: site.date[i], h: site.height[i], ca: site.calcium[i] })).filter(d => by === 'Time of year' || d.ca !== null)
  const px = scaleLinear(by === 'Time of year' ? [0, 366] : [0, Math.max(1, ...points.map(d => d.ca ?? 0))], [pad.l, side - pad.r])
  const [low, high] = extent(points, d => d.h) as [number, number], py = scaleLinear([Math.min(-1, low), Math.max(3, high) * 1.05], [side - pad.b, pad.t])
  const paired = points.filter(d => d.ca !== null), link = paired.length > 9 ? rho(paired.map(d => d.h), paired.map(d => d.ca!)) : null
  const clear = (s: Site) => s.height.filter(v => v > limit).length / s.height.length
  const addis = sites.find(s => s.code === 'ETAD')!, share = (wet: boolean) => { const own = addis.height.filter((_, i) => { const m = Number(addis.date[i].slice(5, 7)); return (m >= 6 && m <= 9) === wet }); return own.filter(v => v > limit).length / own.length }
  return <>
    <div className="frame-controls">
      <strong>Addis has a clear gypsum band on {fmt(100 * share(false), 0)} % of filters from October to May, and on {fmt(100 * share(true), 0)} % from June to September.</strong>
      <ChartGuide trigger="How to read this" heading="A mineral with its own fingerprint">
        <p>Gypsum is calcium sulfate with water in it. It is in plaster, cement and some dry soils. Its water gives narrow infrared bands at 3545, 3405, 2113 and 1621 cm⁻¹. We measure how far the first one rises above the line between its two shoulders.</p>
        <p>We did not look for it. It appeared when we asked which bands follow calcium after ordinary dust is accounted for.</p>
        <p>Three checks support the reading. At Addis the four bands rise and fall together. At the sites where the band is strongest, it follows calcium measured by another instrument (choose Calcium and try Abu Dhabi or Bishoftu). In the dry months at Addis, more of the band comes with more calcium and with extra sulfate, in a ratio of about 1.8 (0.9 to 3.9). Pure gypsum has 2.4.</p>
        <p>One check does not: over the whole year, the band does not follow the sulfate that ammonium leaves over. In the wet months much of that sulfate is probably acidic, which would hide a little gypsum. Gypsum can also form on the filter itself, when acidic sulfate meets calcium dust.</p>
        <p>The grey line marks five times the scatter of blank filters. A band below that is not a detection. Values below zero are not negative gypsum: other matter bends the spectrum there. The band can also be hidden by moist or very organic samples, so “no band” does not prove that there is no gypsum. In the wet months at Addis the weak band at 2113 cm⁻¹ goes too, and little else absorbs there. Dots beyond either end of the left picture are drawn at its edge.</p>
        <p>The height is not a mass. No gypsum of known amount was measured on these filters.</p>
      </ChartGuide>
    </div>
    <div className="frame-controls"><Segmented label="Compare with" options={against} value={by} onChange={setBy} /></div>
    <div ref={box} className="chart-wrap filter-map">
      <svg width={list} height={rows + 40} fontFamily={FONT.family} fontSize={11} role="group" aria-label="Gypsum band of every filter by site">
        <text x={left} y={13} fill={INK.text} fontWeight={600}>All sites, highest median first</text>
        <rect x={0} y={top + sites.indexOf(site) * row} width={list} height={row} rx={3} fill={INK.accent} opacity={.14} />
        {sites.map((s, r) => <text key={s.code} x={left - 8} y={top + (r + .5) * row} dy=".35em" textAnchor="end" fill={INK.text} fontWeight={s === site ? 700 : 400}>{short(s.name)}</text>)}
        <line x1={x(limit)} x2={x(limit)} y1={top} y2={rows} stroke={INK.muted} strokeDasharray="4 3" />
        {strips.map((d, r) => <path key={sites[r].code} d={d} stroke={sites[r] === site ? INK.accent : INK.muted} strokeOpacity={sites[r] === site ? .75 : .38} strokeWidth={6} strokeLinecap="round" fill="none" />)}
        {sites.map((s, r) => <line key={s.code} x1={x(s.middle)} x2={x(s.middle)} y1={top + r * row + 1.5} y2={top + (r + 1) * row - 1.5} stroke={INK.text} strokeWidth={2.4} />)}
        {sites.map((s, r) => <rect key={s.code} x={0} y={top + r * row} width={list} height={row} fill="transparent" style={{ cursor: 'pointer' }} tabIndex={0} role="button" aria-label={'Show ' + s.name} onClick={() => setCode(s.code)} onKeyDown={e => { if (e.key === 'Enter') setCode(s.code) }}
          {...tip.bind([s.name, s.id.length + ' filters', 'Clear band on ' + fmt(100 * clear(s), 0) + ' %', 'Click to show this site'])} />)}
        {[0, 5, 10, 15, 20].map(v => <text key={v} x={x(v)} y={rows + 14} textAnchor="middle" fill={INK.muted}>{v}</text>)}
        <text x={(left + list) / 2} y={rows + 32} textAnchor="middle" fill={INK.text} fontWeight={600}>Gypsum band (10⁻⁴ absorbance)</text>
      </svg>
      <svg width={side} height={side} fontFamily={FONT.family} fontSize={11} role="group" aria-label={'Gypsum band at ' + site.name + ' against ' + by.toLowerCase()}>
        <text x={pad.l} y={13} fill={INK.text} fontWeight={600} fontSize={13}>{site.name}</text>
        <text x={pad.l} y={27} fill={INK.muted}>{points.length} filters{by === 'Calcium' && link !== null ? ', rank correlation ' + fmt(link, 2) : ', all years'}</text>
        <rect x={pad.l} y={pad.t} width={side - pad.l - pad.r} height={side - pad.t - pad.b} fill={INK.empty} opacity={.55} />
        {py.ticks(5).map(v => <g key={v}><line x1={pad.l} x2={side - pad.r} y1={py(v)} y2={py(v)} stroke={v ? INK.grid : INK.axis} /><text x={pad.l - 6} y={py(v)} dy=".35em" textAnchor="end" fill={INK.muted}>{v}</text></g>)}
        <line x1={pad.l} x2={side - pad.r} y1={py(limit)} y2={py(limit)} stroke={INK.muted} strokeDasharray="4 3" />
        {by === 'Time of year' ? months.map((m, i) => (side > 380 || i % 2 === 0) && <text key={m} x={px((i + .5) * 30.5)} y={side - pad.b + 15} textAnchor="middle" fill={INK.muted}>{m}</text>)
          : px.ticks(5).map(v => <text key={v} x={px(v)} y={side - pad.b + 15} textAnchor="middle" fill={INK.muted}>{v}</text>)}
        {points.map(d => { const on = d.id === focusId
          return <circle key={d.id} cx={px(by === 'Time of year' ? place(d.date) : d.ca!)} cy={py(d.h)} r={on ? 6.5 : 4} fill={d.h > limit ? INK.accent : INK.neutral} {...dotFill('standard')} {...dotRim()} {...(on ? { stroke: INK.text, strokeWidth: 2 } : {})} style={{ cursor: 'pointer' }}
            onMouseMove={e => { setHover(d.id); tip.show(e, [d.id + ' · ' + dayText(d.date), 'Gypsum band ' + fmt(d.h, 1), ...(d.ca === null ? [] : ['Calcium ' + fmt(d.ca, 1) + ' µg on the filter'])]) }} onMouseLeave={() => { setHover(null); tip.hide() }} onClick={() => openSample(d.id)} /> })}
        <text x={(pad.l + side) / 2} y={side - 6} textAnchor="middle" fill={INK.text} fontWeight={600}>{by === 'Calcium' ? 'Calcium on the filter (µg)' : 'Time of year'}</text>
        <text transform={`translate(11,${side / 2}) rotate(-90)`} textAnchor="middle" fill={INK.text} fontWeight={600}>Gypsum band</text>
      </svg>
      {tip.node}
    </div>
    <Key items={[{ label: 'Clear band', color: INK.accent }, { label: 'Not clear of the blanks', color: INK.neutral }, { label: 'Site median', color: INK.text, kind: 'line' }, { label: 'Five times the scatter of blanks', color: INK.muted, kind: 'dash' }]} />
  </>
}
