import { useEffect, useMemo, useRef, useState } from 'react'
import * as d3 from 'd3'
import { ChartFrame, Empty, Segmented, Select, Toggle } from '@/components/ChartFrame'
import { StepButton } from '@/components/StepButton'
import { prettyUnit } from '@/components/FieldSelect'
import { baseUnit } from '@/lib/theme'
import { useLinkedSites } from '@/components/dashboard/NetworkSampling'
import { useDimensions } from '@/hooks/useGalleryData'
import { useTooltip } from '@/hooks/useTooltip'
import { useChartOptions } from '@/lib/chartOptions'
import { useDashboardTV, useFitHeight } from '@/lib/chartFit'
import { useDashboardDetails } from '@/lib/dashboardDetails'
import { chemText, f2, fmt, pct } from '@/lib/format'
import { usePrefs } from '@/lib/prefs'
import { siteCards, sortCards, SORTS, type SiteCard } from '@/lib/siteCards'
import { IQR_MIN_N } from '@/lib/stats'
import type { FilterRow, MetaFile } from '@/lib/types'
import { useParamScope, useSearchParam } from '@/lib/url'

const FACES = ['Medians', 'Stats'] as const
type Face = typeof FACES[number]
const SIZES = ['Auto', '1', '2', '4', '6', 'All']
const SPEEDS = ['4', '8', '15', '30']
const ACCENTS = ['Dot', 'Left', 'Right', 'Top', 'Bottom', 'Outline', 'None'] as const

/** Paging is a display choice. The full tile population determines the sort order and bar scales. */
export function SiteCards({ rows, measured, meta, fields, onOpenSite, onCompare }: {
  rows: FilterRow[]; measured?: FilterRow[]; meta: MetaFile; fields: string[]
  onOpenSite?: (code: string) => void; onCompare?: (codes: string[]) => void
}) {
  const fit = useFitHeight()
  const tv = useDashboardTV()
  const wrap = useRef<HTMLDivElement>(null)
  const { width } = useDimensions(wrap)
  const linked = useLinkedSites()
  const scope = useParamScope()
  const [size, setSize] = useSearchParam<string>('sitecards.size', scope.startsWith('network.') ? 'Auto' : 'All', SIZES)
  const [face, setFace] = useSearchParam<Face>('sitecards.face', 'Medians', FACES)
  const [speed, setSpeed] = useSearchParam<string>('sitecards.seconds', '8', SPEEDS)
  const [flip, setFlip] = useSearchParam<string>('sitecards.flip', '1', ['1', '0'])
  const [start, setStart] = useSearchParam<string>('sitecards.page', '1')
  const o = useChartOptions('sitecards', [
    { key: 'accent', label: 'Card accent', choices: ACCENTS, default: 'Dot',
      title: 'Where to show the site color on each card. Bars and trends keep their site colors.' },
    { key: 'sort', label: 'Sort', choices: SORTS, default: 'First field ↓', onChange: () => setStart('1') },
  ])
  const hipsIds = linked?.filters?.state.hipsView?.inScopeIds
  const cards = useMemo(() => siteCards(rows, measured ?? rows, fields, hipsIds), [rows, measured, fields, hipsIds])
  const sort = o.values.sort as typeof SORTS[number]
  const sorted = useMemo(() => sortCards(cards, sort), [cards, sort])
  const maxima = useMemo(() => fields.map((_, i) => d3.max(cards, c => c.stats[i]?.summary?.median) ?? 0), [cards, fields])
  const readable = usePrefs().density === 'readable'
  const tvFont = Math.max(14, Math.min(40, Math.floor((fit ?? 730) / 56), Math.floor((width + 10) / 27)))
  const columns = Math.max(1, Math.floor((width + 4) / (tv ? 14.5 * tvFont : readable ? 225 : 194)))
  // Budget for the taller Stats side and both toolbars. An explicit size may still scroll.
  const capacity = Math.min(6, columns * Math.max(1, Math.floor(tv ? ((fit ?? 640) / tvFont - 3) / 22
    : ((fit ?? 640) - (readable ? 155 : 125)) / (readable ? 330 : 285))))
  const requestedCount = size === 'All' ? Math.max(1, cards.length) : size === 'Auto' ? capacity : Number(size)
  // A TV has no scroll controls. Even "All" must page when the sheet can't show every site.
  const count = tv ? Math.min(capacity, requestedCount) : requestedCount
  const pages = Math.max(1, Math.ceil(cards.length / count))

  // Save a manual position, but never write history or a new shared view on each timer tick.
  const [manual, setManual] = useState<{ page: number; face: Face } | null>(null)
  const [broadcast, setBroadcast] = useState<typeof manual>(null)
  const playing = tv ? broadcast : manual
  const play = tv ? setBroadcast : setManual
  useEffect(() => { if (!tv) setBroadcast(null) }, [tv])
  const [over, setOver] = useState(false)
  const [focused, setFocused] = useState(false)
  const [hidden, setHidden] = useState(document.hidden)
  const held = hidden || (!tv && (over || focused))
  const current = playing?.face ?? face
  const requested = playing?.page ?? Number(start) - 1
  const page = Number.isInteger(requested) && requested >= 0 && requested < pages ? requested : 0
  const begin = page * count
  const visible = sorted.slice(begin, begin + count)
  const codes = visible.map(c => c.code).join(',')
  const canPlay = !!visible.length && (pages > 1 || flip === '1')
  const setGroup = linked?.source === scope ? linked.setGroup : undefined
  const hover = linked?.hover
  useEffect(() => {
    if (!setGroup || !codes || (!tv && pages === 1)) return
    setGroup(codes.split(','))
    return () => setGroup([])
  }, [setGroup, codes, pages, tv])
  useEffect(() => () => { hover?.(null) }, [hover, codes])
  useEffect(() => {
    const update = () => setHidden(document.hidden)
    document.addEventListener('visibilitychange', update)
    return () => document.removeEventListener('visibilitychange', update)
  }, [])
  useEffect(() => {
    if (!canPlay) { play(null); return }
    if ((!tv && !playing) || held) return
    const timer = window.setTimeout(() => {
      if (flip === '1' && current === 'Medians') play({ page, face: 'Stats' })
      else play({ page: (page + 1) % pages, face: flip === '1' ? 'Medians' : current })
    }, Number(speed) * 1000)
    return () => window.clearTimeout(timer)
  }, [playing, play, tv, held, canPlay, current, flip, page, pages, speed, codes])
  const stop = (at = page, side = current) => {
    play(null)
    setStart(String(at + 1))
    setFace(side)
  }
  const compact = !tv && fit !== null && fit < 380 && width > 680
  const grouped = pages > 1
  const showCompare = onCompare && grouped && visible.length > 1
  return <ChartFrame id="sitecards" title="Site cards — measurements and coverage" exportable={false} controls={o.controls()}>
    <div ref={wrap} className={`card-browser${compact ? ' short' : ''}`} style={fit === null ? undefined : { height: Math.max(180, fit), fontSize: tv ? tvFont : undefined }}>
      {!cards.length ? <Empty>No sites in this subset.</Empty> : <>
        {tv ? <div className="tv-card-heading">
          <strong>{current === 'Stats' ? 'Site statistics' : 'Site medians'}</strong>
          <span>{begin + 1}–{begin + visible.length} of {cards.length}</span>
          {canPlay && !held && <span key={`${codes}/${current}/${speed}`} className="card-timer" style={{ animationDuration: `${speed}s` }} />}
        </div> : <>
        <div className="card-toolbar">
          <strong>Site cards</strong>
          <Segmented value={current} options={FACES} onChange={side => stop(page, side)} />
          <Select label="" title="Sites per group" value={size} options={SIZES} onChange={v => { stop(0); setSize(v) }}
            optionLabel={v => v === 'Auto' ? `Auto · ${capacity}` : v === 'All' ? 'All sites' : v === '1' ? '1 site' : `${v} sites`} />
        </div>
        <div className="card-playback">
          <div className="card-step">
            {grouped && <StepButton dir="prev" label="Previous group of sites" onClick={() => stop((page + pages - 1) % pages)} />}
            <span aria-live={playing ? 'off' : 'polite'}>{grouped ? `${begin + 1}–${begin + visible.length} of ${cards.length}` : `${cards.length} site${cards.length === 1 ? '' : 's'}`}</span>
            {grouped && <StepButton dir="next" label="Next group of sites" onClick={() => stop((page + 1) % pages)} />}
          </div>
          <button type="button" className="btn card-play" disabled={!canPlay}
            aria-label={playing ? 'Pause site cards' : 'Play site cards'}
            onClick={() => playing ? stop() : play({ page, face: current })}>
            <span aria-hidden>{playing ? 'Ⅱ' : '▶'}</span> {playing ? 'Pause' : 'Play'}
          </button>
          <Select label="" title="Time per side" value={speed} options={SPEEDS} optionLabel={v => `${v} s`} onChange={setSpeed} />
          <Toggle label="Flip" title="Show both sides before moving to the next group" checked={flip === '1'} onChange={v => { stop(); setFlip(v ? '1' : '0') }} />
          {playing && !held && <span key={`${codes}/${current}/${speed}`} className="card-timer" style={{ animationDuration: `${speed}s` }} />}
        </div>
        </>}
        <div className={`site-cards${tv || (grouped && !compact) ? ' grouped' : ''}${fit && (fit - 120) / Math.ceil(visible.length / columns) < 340 ? ' dense' : ''}`}
          data-accent={o.values.accent}
          style={{ gridTemplateColumns: `repeat(${Math.min(columns, visible.length)}, minmax(0, 1fr))` }}
          onPointerEnter={e => { if (e.pointerType === 'mouse') setOver(true) }} onPointerLeave={() => setOver(false)}
          onFocus={() => setFocused(true)} onBlur={() => setFocused(false)}>
          {visible.map(c => <Card key={c.code} card={c} meta={meta} face={current} maxima={maxima} onOpen={onOpenSite}
            onInspect={() => stop()} />)}
        </div>
        {!tv && <div className="card-foot">
          <span>{playing && held ? 'Paused while reading' : current === 'Stats' ? 'Counts open contributing filters. IQR needs at least 4.' : 'Bars compare sites. Lines show monthly medians.'}</span>
          {showCompare && <button type="button" className="btn" onClick={() => onCompare(visible.map(c => c.code))}>Compare {visible.length} sites</button>}
        </div>}
      </>}
    </div>
  </ChartFrame>
}

function Card({ card: c, meta, face, maxima, onOpen, onInspect }: {
  card: SiteCard; meta: MetaFile; face: Face; maxima: number[]; onOpen?: (code: string) => void; onInspect: () => void
}) {
  const linked = useLinkedSites()
  const tv = useDashboardTV()
  const details = useDashboardDetails()
  const wrap = useRef<HTMLElement>(null)
  const tip = useTooltip(wrap)
  const recent = linked?.sampling?.groups.Recent.has(c.code)
  const earlier = linked?.sampling?.groups.Earlier.has(c.code)
  const header = <><span className="swatch" style={{ background: c.color }} /><strong>{c.site}</strong>
    <span className="site-card-n">{c.code}</span></>
  return <article ref={wrap} aria-label={c.site} className={`site-card${!tv && linked?.hovered === c.code ? ' highlighted' : ''}`}
    style={{ ['--site' as string]: c.color }}
    onMouseEnter={() => linked?.hover(c.code)} onMouseLeave={() => linked?.hover(null)}
    onFocus={() => linked?.hover(c.code)} onBlur={() => linked?.hover(null)}>
    {tv ? <div className="site-card-head">{header}</div> :
      <button className="site-card-head" type="button" disabled={!onOpen} onClick={() => onOpen?.(c.code)}
        title={`Open ${c.site} (${c.code}) on its own`}>{header}</button>}
    <div className="site-card-dates">
      <span>{c.n.toLocaleString()} {c.n === 1 ? 'filter' : 'filters'}</span>
      {(recent || earlier) && <span className={recent ? 'recent' : ''}>{recent ? 'Recent' : 'Earlier'}</span>}
      {c.from && c.to && <span className="site-card-period">{c.from} → {c.to}</span>}
    </div>
    {c.stats.map(({ asked, field, summary: s, linearised, equivalent, missing, spark, contributors }, i) => {
      const unit = prettyUnit(meta.field_units[field])
      const note = equivalent ? `${field} in place of ${asked}. ${equivalent.basis}. Source · ${equivalent.source.label}` : undefined
      const spread = s && s.n >= IQR_MIN_N ? `${f2(s.q25)}–${f2(s.q75)}` : '—'
      return <div key={i} className="site-card-row">
        <div className="site-card-label">
          <span title={note ?? field}>{chemText(field)}</span>
          {s && (tv ? <span>{s.n}/{c.n}</span> : <button type="button" className="pill-link" disabled={!details} aria-label={`Show ${s.n} contributing filters for ${field} at ${c.site}`}
            onClick={() => { tip.hide(); onInspect(); details?.({ title: `${c.site} · ${chemText(field)}`, rows: contributors, fields: [field], note }) }}>
            {s.n}/{c.n}
          </button>)}
        </div>
        {!s ? <span className="site-card-none" {...tip.bind([field, missing?.text ?? '', missing?.source?.label ?? ''])}>
          {missing?.inSelection ? 'No values in view' : 'Not measured'}
        </span> : <>
          <div className="site-card-reading">
            {face === 'Stats' && <span>Median</span>}<strong>{tv ? f2(s.median) : fmt(s.median)}</strong><span>{linearised == null ? unit : baseUnit(unit)}</span>
            {face === 'Medians' ? <Spark pts={spark} color={c.color} /> : <span className="site-card-share">{pct(s.n / c.n)}</span>}
          </div>
          {face === 'Medians' ? <div className="site-card-bar" {...tip.bind([field, `Median ${fmt(s.median)} ${unit} · ${s.n} filters`,
            `Largest site median ${fmt(maxima[i])} ${unit}`, ...(note ? [note] : [])])}>
            <span style={{ width: `${maxima[i] > 0 ? 100 * Math.max(0, s.median) / maxima[i] : 0}%` }} />
          </div> : <div className="site-card-spread">Mean {f2(s.mean)} · IQR {spread}</div>}
          {linearised != null && <span className="site-card-hips" title={unit}>{linearised} of {s.n} linearised</span>}
        </>}
      </div>
    })}
    {tip.node}
  </article>
}

function Spark({ pts, color }: { pts: { t: Date; v: number }[]; color: string }) {
  if (pts.length < 2) return null
  const w = 76, h = 22
  const x = d3.scaleTime().domain(d3.extent(pts, p => p.t) as [Date, Date]).range([1, w - 1])
  const y = d3.scaleLinear().domain(d3.extent(pts, p => p.v) as [number, number]).range([h - 1, 1])
  return <svg className="site-card-spark" viewBox={`0 0 ${w} ${h}`} role="img" aria-label={`${pts.length} monthly medians`}>
    <path d={d3.line<{ t: Date; v: number }>().x(p => x(p.t)).y(p => y(p.v))(pts) ?? ''} fill="none" stroke={color} strokeWidth={1.4} />
  </svg>
}
